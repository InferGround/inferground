//! Launch of the eight service-mode rank workers from compiled-in defaults (OSS M-HY4):
//! what the internal Python capacity runtime (`configurations`,
//! `environment`) and its benchmark launcher (`launch_spec`) build for
//! the official stage, in Rust, so `inferground serve` needs no harness.
//!
//! The defaults are the adopted official configuration (the tuning wrap-up report): three MTP
//! drafts with per-request draft source, prefill-first steps with a prefill delay of 30
//! passes, mixed steps, the verify graph and 4,096 rows per rank and step. Where the runtime
//! artifacts live is a [`Layout`]; `prepare` writes it, and until then it can name the
//! measured bundles directly.
use crate::serve_front::{Spec, WorkerSpec, RANKS};
use crate::weights::RevertSet;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The "model x hardware" defaults of one build.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Defaults {
    pub active_per_rank: u32,
    pub chunk_rows: u32,
    pub resident_tokens: u32,
    pub score_bytes: u64,
    /// MTP's drafts per request, or with DFly2 on its draft depth K (1 to [`DFLY_DRAFTS`],
    /// hy4-serve `[scheduler] speculative_drafts`). 0 with both off.
    pub mtp_drafts: u8,
    /// DFly2 speculative decoding (hy4-serve `[scheduler] speculative = "dfly"`, [`with_dfly`]):
    /// every rank loads the five draft layers and verifies `mtp_drafts` (K) drafts per request
    /// and step, on the smaller pool [`B200X8_DFLY_RESIDENT_TOKENS`] (the same for every K). On by
    /// default ([`DFLY_BY_DEFAULT`]); off writes no key into a rank configuration.
    pub dfly: bool,
    /// With DFly2 on, the backlog-gated draft depth: the drafts a decoding request verifies at most
    /// in a step planned while its rank's queued prompt tokens exceed `backlog_tokens` (hy4-serve
    /// `[scheduler] speculative_prefill_drafts`, 0 to K, default [`DFLY_DEFAULT_PREFILL_DRAFTS`],
    /// and `speculative_backlog_tokens`, default [`DFLY_DEFAULT_BACKLOG_TOKENS`];
    /// [`with_backlog_drafts`]); written as the service's `prefill_drafts` and `backlog_tokens`
    /// with DFly2 on only.
    pub prefill_drafts: u8,
    pub backlog_tokens: u32,
    /// The most rows all ranks put into one step (hy4-serve `[scheduler] step_rows`,
    /// [`with_step_rows`]): [`default_step_rows`] of the mode (17,920 with DFly2, 8,192 off).
    /// Above 8,192 the startup bound reserves the prefill layer's overflow block for the worst
    /// routing (`serve_scheduler::overflow_reserve_bytes`) and the default pool shrinks by it
    /// ([`default_pool`]). Written as the configuration's `step_rows` when not 8,192.
    pub step_rows: u32,
    pub verify_graph: bool,
    pub policy: &'static str,
    pub prefill_delay: Option<u32>,
    pub mixed_steps: bool,
    pub lookup_drafts: bool,
    /// The device-tier prefix cache. Off in these launch defaults (ig-hy4-serve and the measured
    /// stages); `inferground serve` turns it on through hy4-serve's built-in default configuration
    /// (`[scheduler] prefix_cache = true`, with the host tier behind it). Off writes no key, so a
    /// rank configuration without one is the measured one: the official harness stages never
    /// carry the key and keep measuring with the cache off.
    pub prefix_cache: bool,
    /// The host tier behind the prefix cache: bytes for the whole server (`--kv-host-cache-size`,
    /// split evenly over the ranks); 0 turns it off. Only with `prefix_cache`.
    pub host_cache_bytes: u64,
    /// The disk tier behind the host tier (`--kv-disk-cache-dir`, `--kv-disk-cache-size`): an
    /// absolute directory shared by every rank, and the size limit of its files.
    pub disk_cache: Option<(std::path::PathBuf, u64)>,
    /// Where `host_cache_bytes` came from, for the ranks' `HOST_TIER` lines: the source
    /// (`auto`, `user`, `default`, `off(default)`), the free host memory and the reserve it was based on.
    pub host_cache_origin: Option<(String, Option<u64>, Option<u64>)>,
    /// Batch-invariant logits (hy4-serve `[scheduler] batch_invariant`). On
    /// by default. Written explicitly, on or off, into every rank
    /// configuration: the worker's reading of an absent key (off, the derivation baseline) is
    /// for configurations from before the switch, never the path a served default takes.
    pub batch_invariant: bool,
    /// Image input (hy4-serve `[scheduler] vision`; P6). On by default:
    /// every rank opens the vision tower (`service.vision`, its kernel group in
    /// `service.vision_kernels`) and the front end takes requests with an image. Off: no rank
    /// loads the tower, and a request with an image is refused (HTTP 400). Written explicitly, on
    /// or off, into every rank configuration ([`worker_config`]).
    pub vision: bool,
    /// The attention output gate's projection reuses q_a's quantization of the same normed rows
    /// (hy4-serve `[scheduler] share_qkv_gate_quant`): the same bits, one quantization fewer per
    /// layer. On by default; on writes the key, off writes none (the worker's absent-key reading
    /// is off, or `HY4_DEBUG_SHARE_QKV_GATE_QUANT=1` for harness-staged runs).
    pub share_qkv_gate_quant: bool,
    /// Every row of a sparse MLA decode in one launch on the static tile scheduler of the patched
    /// libfmha.so (hy4-serve `[scheduler] static_sparse_decode`), instead of at most one row per SM
    /// per launch. The same bits. On by default; on writes the key, off writes none (the worker's
    /// absent-key reading is off, or `HY4_DEBUG_STATIC_SPARSE_DECODE=1` for harness-staged runs).
    pub static_sparse_decode: bool,
    /// The iHC on hpc-ops' kernels ([`IHC_GROUP`]; hy4-serve `[scheduler] ihc_hpc`): its pre, its
    /// fused post_pre between sublayers and its head, instead of the stage A pre and post. Another
    /// reduction order, so the outputs change. Off by default; on writes the layout's ihc group
    /// directory, off writes no key. Every launch path refuses it on without the group
    /// ([`launch_ihc`]); a configuration written anyway has null, which the worker refuses.
    pub ihc_hpc: bool,
    /// Pooled prefill (hy4-serve `[scheduler] pooled_prefill`; `cp_plan`): the ranks compute
    /// slices of each other's prompts in one step. Here `true` means the pool below already gave up
    /// its share ([`B200X8`] has `false`, the pool before the cut); hy4-serve turns it on unless the
    /// key says otherwise ([`POOLED_PREFILL_BY_DEFAULT`]). On ([`with_pooled_prefill`]),
    /// every layer's KV allocation keeps its size and its last [`crate::cp_plan::CP_SCRATCH_TOKENS`]
    /// slots hold a pooled step's foreign rows, and the exchange buffers take the bytes of
    /// [`crate::cp_plan::CP_EXCHANGE_TOKENS`] more, so the KV pool per rank (`resident_tokens`) is
    /// that much smaller. On writes the configuration's `pooled_prefill`; off writes no key.
    pub pooled_prefill: bool,
    /// Mega MoE (hy4-serve `[scheduler] mega_moe`, off by default: [`MEGA_MOE_BY_DEFAULT`]): the
    /// routed experts of every MoE layer run DeepGEMM's fused kernel (dispatch, expert GEMMs,
    /// combine); the shared expert runs before it. Here `true` means the pool below already gave
    /// up the bytes it adds ([`with_mega_moe`], [`MEGA_MOE_ADDED_BYTES`]). On sets `HY4_MEGA_MOE=1` for every worker
    /// ([`prepare_launch`]). Outputs are not bitwise equal to off.
    pub mega_moe: bool,
    /// The checkpoint's BF16 attention-input linears served at BF16 (hy4-serve `[scheduler]
    /// bf16_attention_inputs`, off by default): the revert table `weights::BF16_REVERT_ATTENTION_INPUTS`
    /// (layer 0's ten BF16 linears and its indexer, q_a, kv_a and q_b on every layer, the shared
    /// experts) instead of `weights::BF16_REVERT` (the shared experts). Its BF16 banks hold more bytes,
    /// so the default pool of every mode is that table's ([`default_pool_in`], [`revert_set`]), held
    /// to that table's floors ([`min_served_context`], [`dfly_min_resident_tokens`]). Apply it first
    /// ([`with_bf16_attention_inputs`]). On writes the rank configuration's `bf16_attention_inputs`,
    /// which makes every worker serve that table (`weights::select_revert_set`); off writes no key, so
    /// a configuration with it off is byte for byte the one before the switch.
    pub bf16_attention_inputs: bool,
    pub sync_timeout_ms: u64,
    /// Front end: requests submitted but not admitted before `Busy` (the CLI's `--max-queued-requests`).
    pub queue_capacity: usize,
    pub request_timeout: Duration,
    pub ready_timeout: Duration,
    /// The one-shot same-plan gate (`Spec::hold_submissions`): the front end forwards no
    /// submission until this many are registered, then all of them in registration order, and
    /// every rank's configuration carries `service.hold`, so no worker steps before the
    /// front end's `release`. 0 (off) writes no key. Host-only: set by `ig-hy4-serve
    /// --stage-manifest --hold-submissions N` ([`hold_count`]), never by a served build.
    pub hold_submissions: usize,
}

/// The measured `free_before_cache` of a rank of the served configuration, 56,861,786,112 B: the
/// smallest in the ready events of the measured runs on the build that casts every BF16 linear (on
/// both test machines; most show 56,861,851,648 B, a few 64 KiB less). No measured run had vision
/// on; the vision path loads after the cache, so this value does not depend on it.
pub const MEASURED_FREE_BEFORE_CACHE: u64 = 56_861_786_112;
/// The startup bound with vision on at 1,048,576 resident tokens and batch_invariant on
/// (`capacity_forward::cache_upper_bound`): the text bound 52,659,945,476 B, the vision budget
/// 3,863,113,728 B and the allocations after startup (`capacity_forward::lazy_bytes`, 509,607,936 B).
/// The measured free memory alone falls 170,881,028 B short of it; the bytes freed before the cache
/// opens cover that.
pub const VISION_ON_BOUND_AT_1M: u64 = 56_523_059_204 + crate::forward_device::capacity::lazy_bytes(true);
/// What every resident token adds to the bound: the FP8 main cache, 576 B on 78 layers, plus the
/// index caches' 132 B x 22 the bound counts.
pub const KV_BYTES_PER_TOKEN: u64 = 576 * 78 + 132 * 22;
/// Kept above the vision-on bound after the pool shrinks, 128 MiB: cudaMalloc rounding of the BF16
/// banks' allocations (at most 2 MiB each), the BF16 kernels' modules (loaded lazily on their first
/// launch, after the startup check, so the margin covers them and the bound does not), and the
/// uncertainty of a free memory measured on the build that cast every BF16 linear. The first GPU
/// run's ready event (`free_before_cache` minus `cache_upper_bound`) must show at least this much.
pub const KV_POOL_MARGIN: u64 = 128 << 20;

/// What the workspace changes of this build free before the cache opens, against the measured run
/// (each one host-side, the kernels' arguments unchanged):
/// - the MoE combine source (workspace slot 10, 855,638,016 B) over slots 2 and 6, whose last reads
///   precede its writes (`r5_native_moe_budget::shared_combine_layout`; apart while the layer dump
///   is on);
/// - the dense layer's SwiGLU input rows (gate and up of the dense intermediate in BF16 at 4096 rows,
///   301,989,888 B) in the MoE gate/up slot 6 (`r5_native_dense::Runtime::adopt_dense_gate_up`);
/// - the prefill layer's unread workspace slot 14 (the grouped rows times the MoE intermediate in
///   BF16, 285,212,672 B; a placeholder of `r5_native_moe::PREFILL_UNUSED_SLOT_BYTES` kept, counted as
///   one 2 MiB allocation: 283,115,520 B);
/// - the dense output scratch at Hy4's widest n, `r5_native_dense::MAX_N` (18432) instead of 28672
///   (83,886,080 B at 4096 rows).
///
/// The last three follow their constants; the combine source is [`COMBINE_SOURCE_SAVING`]. Returning
/// the libtorch caching allocator's cache at the end of loading frees more (`HY4_STARTUP_EMPTY_CACHE`,
/// [`EMPTY_CACHE_RETURNED`]): not part of this sum.
pub const WORKSPACE_SAVINGS: u64 = {
    use crate::hy4_contract::{DENSE_INTERMEDIATE, MOE_INTERMEDIATE};
    use crate::serving_batch::MAX_STEP_ROWS as ROWS;
    let combine = COMBINE_SOURCE_SAVING as usize;
    let swiglu = ROWS * 2 * DENSE_INTERMEDIATE as usize * 2;
    let slot_14 = crate::r5_native_moe::budget::NORMAL_GROUPED * MOE_INTERMEDIATE as usize * 2
        - crate::r5_native_moe::PREFILL_UNUSED_SLOT_BYTES.next_multiple_of(2 << 20);
    let scratch = ROWS * (28_672 - crate::r5_native_dense::MAX_N) * 2;
    (combine + swiglu + slot_14 + scratch) as u64
};

/// The largest KV pool per rank (whole pages of 128 tokens, at most 1,048,576) that keeps the
/// vision-on startup bound below the measured free memory once the ranks hold `added` more bytes and
/// `freed` fewer before the cache opens:
///
/// `tokens = 1,048,576 - 128 * ceil((need - available) / (128 * per_token))`, or 1,048,576 when
/// `need <= available`; `need` = [`VISION_ON_BOUND_AT_1M`] + `added` + `margin`, `available` =
/// [`MEASURED_FREE_BEFORE_CACHE`] + `freed`, `margin` = [`KV_POOL_MARGIN`], `per_token` =
/// [`KV_BYTES_PER_TOKEN`].
pub const fn resident_tokens_for(added: u64, freed: u64) -> u32 {
    let available = MEASURED_FREE_BEFORE_CACHE + freed;
    let need = VISION_ON_BOUND_AT_1M + added + KV_POOL_MARGIN;
    if need <= available {
        return 1_048_576;
    }
    let pages = (need - available).div_ceil(KV_BYTES_PER_TOKEN).div_ceil(128);
    assert!(pages < 8192, "the pool would be empty");
    1_048_576 - pages as u32 * 128
}

/// The MoE combine source's part of [`WORKSPACE_SAVINGS`]: workspace slot 10 at 4096 rows, placed
/// over slots 2 and 6 (`capacity_forward`'s tests compare it with the MoE budget's geometry). With
/// the layer dump on, slot 10 stays apart (the dump reads slots 2 and 6 after a layer), so this is
/// not freed ([`layer_dump_resident_tokens`]).
pub const COMBINE_SOURCE_SAVING: u64 = 855_638_016;

/// What returning the libtorch caching allocator's cache at the end of loading frees per rank: the
/// smallest `returned` of `HY4_STARTUP_EMPTY_CACHE` over the ranks of a GPU run of this build with
/// vision on (every rank returned the same, with `batch_invariant` on and off). The default pool
/// counts it with [`WORKSPACE_SAVINGS`].
pub const EMPTY_CACHE_RETURNED: u64 = 3_472_883_712;

// What the default pools below were checked against: startups measured on the shipped revert
// table. A rank's slack is its ready event's `free_before_cache` less its `cache_upper_bound`
// (for a refused start, the retire line's `free_before_retire` less its bound). Each term is the
// change in slack between two starts that differ in one switch, net of the pool's change; with
// vision and batch_invariant on throughout:
//
// | DFly2 | pooled | Mega | pool      | slack (B)     |
// |-------|--------|------|-----------|---------------|
// | off   | off    | off  | 1,048,576 | 1,936,822,268 |
// | on    | off    | off  |   917,120 | 1,011,193,852 |
// | off   | on     | off  | 1,031,552 | 1,323,609,084 |
// | on    | on     | off  |   900,096 |   397,980,668 |
// | off   | on     | on   |   936,832 | 1,120,087,036 |
// | on    | on     | on   |   805,376 |    77,915,132 |
//
// The first row sets the base ([`MEASURED_BASE_SHORTFALL`]); rows two and three set DFly2's and
// pooled prefill's costs; with those, the fourth row is predicted to the byte. The last two set Mega
// MoE's cost in each speculative mode. The last row is below [`KV_POOL_MARGIN`]: the cut tokens of
// pooled prefill and Mega MoE ([`pooled_cut_tokens`], [`mega_cut_tokens`]) take fewer bytes than
// those features hold, which DFly2's charge ([`DFLY_ADDED_BYTES`], more than it holds) had covered
// with DFly2 on, and the 1,048,576 cap with DFly2 off; a larger revert table uncovered it.
// [`measured_pool`] counts every term as measured, and a default pool is the smaller of the two.

/// The measured slack of the first row of the table above, below what [`resident_tokens_for`]
/// predicts at the full pool: 5,865,472 B.
pub const MEASURED_BASE_SHORTFALL: u64 = 5_865_472;
/// What DFly2 takes from the slack at its default step rows, less the overflow block those rows add
/// (`serve_scheduler::overflow_reserve_bytes`, counted apart): its weights, its verify rows and its
/// workspace's reserve as they are allocated, 2,975,546,368 B ([`DFLY_ADDED_BYTES`] charges
/// 862,180,096 B more).
pub const DFLY_MEASURED_BYTES: u64 = 2_975_546_368;
/// What pooled prefill takes from the slack: the scratch region in the startup bound, the
/// exchange's buffer and communicator (`HY4_POOLED_PREFILL_EXCHANGE`: 25,083,904 B and 440,483,836
/// B), and 178,257,924 B more, not attributed yet (retiring the exchange returns 417,333,248 B):
/// 1,427,505,152 B in all ([`pooled_cut_tokens`] gives up 814,291,968 B).
pub const POOLED_MEASURED_BYTES: u64 = 1_427_505_152;
/// What Mega MoE takes from the slack with DFly2 off (4,734,169,088 B) and on (4,850,712,576 B):
/// [`MEGA_MOE_ADDED_BYTES`] (4,527,808,896 B) is 206,360,192 B and 322,903,680 B short. Which
/// allocations hold the difference, and why it differs between the modes, is not known yet; it is
/// counted as measured.
pub const MEGA_MEASURED_BYTES: [u64; 2] = [4_734_169_088, 4_850_712_576];
/// The revert table the startups above ran with: the shared experts of layers 1 to 77.
pub const MEASURED_TABLE: &[crate::weights::Bf16Revert] =
    &[crate::weights::Bf16Revert { first: 1, last: 77, families: &[crate::weights::Bf16Family::SharedExperts] }];
/// Per BF16 bank beyond [`MEASURED_TABLE`]'s, what a table's banks take from the slack beyond their
/// bytes (`r5_native_dense::bf16_bank_extra_bytes_in`), rounded up to 64 KiB: 512 KiB. Measured with
/// 162 more banks (every layer's QkvA and QueryB, all of layer 0's), with Mega MoE and pooled
/// prefill on: 79,390,720 B with DFly2 on and 81,487,872 B with it off, 503,012 B a bank at most.
/// The allocations' 2 MiB rounding accounts for at most 51,118,080 B of it, and the torch cache's
/// return at the end of loading falls with these tables (679,477,248 B with DFly2 on); where the
/// rest goes is not known yet.
pub const BF16_BANK_MEASURED_EXTRA: u64 = 512 << 10;

/// The step the default pool is rounded down to, in tokens: a multiple of the 128-token page that
/// divides 1,048,576. 128 keeps [`resident_tokens_for`]'s value itself; 65,536 makes the default a
/// round tier (1,048,576 when the full pool keeps the margin, else 983,040, 917,504, ...), which keeps
/// the margin plus what the rounding gives up.
pub const KV_POOL_TIER: u32 = 128;
const _: () = assert!(KV_POOL_TIER.is_multiple_of(128) && 1_048_576u32.is_multiple_of(KV_POOL_TIER));

/// `tokens` rounded down to a whole number of `tier` tokens.
pub const fn round_to_tier(tokens: u32, tier: u32) -> u32 {
    tokens - tokens % tier
}

/// `hw-b200x8`'s KV pool per rank, in tokens, by default: [`resident_tokens_for`] the bytes the BF16
/// banks of the revert table (`weights::BF16_REVERT`) hold beyond the FP8 packs of the same roles
/// (`r5_native_dense::bf16_bank_extra_bytes_in`) and the bytes freed before the cache opens
/// ([`WORKSPACE_SAVINGS`] plus [`EMPTY_CACHE_RETURNED`]), rounded down to [`KV_POOL_TIER`]. Those two
/// constants are where a measured return and a round tier are set; nothing else changes with them.
/// For the shipped table (the shared experts' GateUp and Down on layers 1 to 77, 2,883,944,448 B)
/// against 1,524,629,504 + 3,472,883,712 B freed: the need (60,050,829,316 B) stays below the
/// available memory (61,859,299,328 B), so the pool is the full 1,048,576, 1,942,687,740 B above the
/// vision-on bound with batch_invariant on (1,061,883,900 B with it off). Without the cache's return
/// the formula would give up 34,816 tokens (1,013,760); a return of 1,664,413,700 B or more keeps the
/// full pool. `[scheduler]
/// resident_tokens` in the serve configuration overrides it (a whole number of pages; a round tier
/// below this default keeps more margin, one above it is refused at startup by the bound). A request
/// longer than the pool is refused as too long. A GPU run of this build read 58,971,586,560 B as
/// `free_before_cache`, 3,768,320 B below this estimate and 1,938,919,420 B above the vision-on bound
/// at the full pool.
pub const B200X8_RESIDENT_TOKENS: u32 = round_to_tier(
    resident_tokens_for(
        crate::r5_native_dense::bf16_bank_extra_bytes_in(RevertSet::Shipped) as u64,
        WORKSPACE_SAVINGS + EMPTY_CACHE_RETURNED,
    ),
    KV_POOL_TIER,
);
const _: () = assert!(B200X8_RESIDENT_TOKENS.is_multiple_of(128));

/// The most drafts per request and step (K) DFly2 runs; a DFly2 launch's `mtp_drafts` is 1 to this.
/// The pool and the startup bound are sized for it, so they are the same for every K.
pub const DFLY_DRAFTS: usize = crate::forward_device::capacity_dfly_weights::DFLY_DRAFTS;
/// Whether `hw-b200x8` serves with DFly2 by default (hy4-serve's `[scheduler] speculative` default
/// and `ig-hy4-serve --dfly`'s): the one place the default speculative mode is set. [`B200X8`]
/// follows it (mode, depth, pool); `speculative = "off"` or `--disable-speculative-decoding` turn
/// DFly2 off, and the pool is then [`B200X8_RESIDENT_TOKENS`].
pub const DFLY_BY_DEFAULT: bool = true;
/// DFly2's draft depth K by default (hy4-serve `[scheduler] speculative_drafts`, 1 to
/// [`DFLY_DRAFTS`]): the one place the default depth is set.
pub const DFLY_DEFAULT_DRAFTS: u8 = 5;
const _: () = assert!(DFLY_DEFAULT_DRAFTS >= 1 && DFLY_DEFAULT_DRAFTS as usize <= DFLY_DRAFTS);
/// The drafts a decoding request verifies at most, by default, in a step planned while its rank's
/// queued prompt tokens exceed the backlog ([`DFLY_DEFAULT_BACKLOG_TOKENS`]), with DFly2 on
/// (hy4-serve `[scheduler] speculative_prefill_drafts`): 0, its last token alone, so the prompts
/// get the rows. At or below the backlog every step verifies all K.
pub const DFLY_DEFAULT_PREFILL_DRAFTS: u8 = 0;
/// The queued prompt tokens per rank above which a step verifies the prefill drafts only, by
/// default (hy4-serve `[scheduler] speculative_backlog_tokens`).
pub const DFLY_DEFAULT_BACKLOG_TOKENS: u32 = 4096;
// Always true at 0; it holds a raised default to the default K.
#[allow(clippy::absurd_extreme_comparisons)]
const _: () = assert!(DFLY_DEFAULT_PREFILL_DRAFTS <= DFLY_DEFAULT_DRAFTS);
/// Rows per rank and step (`chunk_rows`) by default with DFly2 on; off, [`CHUNK_ROWS`]. An explicit
/// `[scheduler] chunk_rows` wins over either. 2,240: a prompt chunk of 2,048 rows beside the rank's
/// verify rows (32 requests of 1 + K = 6 rows), so an 8,192-token prompt takes four steps, not five.
pub const DFLY_CHUNK_ROWS: u32 = 2240;
/// Rows per rank and step by default with DFly2 off.
pub const CHUNK_ROWS: u32 = 4096;

/// The default `chunk_rows` of a speculative mode: [`DFLY_CHUNK_ROWS`] with DFly2 on,
/// [`CHUNK_ROWS`] off.
pub const fn default_chunk_rows(dfly: bool) -> u32 {
    if dfly { DFLY_CHUNK_ROWS } else { CHUNK_ROWS }
}

/// The default machine step rows of a speculative mode: `serve_scheduler::DFLY_MACHINE_STEP_ROWS`
/// (17,920) with DFly2 on, `serve_scheduler::MACHINE_STEP_ROWS` (8,192) off.
pub const fn default_step_rows(dfly: bool) -> u32 {
    (if dfly { crate::serve_scheduler::DFLY_MACHINE_STEP_ROWS } else { crate::serve_scheduler::MACHINE_STEP_ROWS }) as u32
}

/// The least served context of a launch on its default pool ([`context_limit`]): a machine step
/// rows whose overflow reserve takes it lower is refused ([`with_step_rows`]). The shipped revert
/// table's floor; with `bf16_attention_inputs` on it is [`MIN_SERVED_CONTEXT_ATTENTION_INPUTS`]
/// ([`min_served_context`]).
pub const MIN_SERVED_CONTEXT: u32 = 900_000;
/// [`MIN_SERVED_CONTEXT`] with `bf16_attention_inputs` on ([`Defaults::bf16_attention_inputs`]): that
/// table's BF16 banks hold 4,389,640,192 B more per rank, which the default pool gives up (91,776
/// tokens with DFly2 on at its default step rows: 825,344, a served context of 825,334). The floor is
/// lowered for that table only, to 800,000, never for the shipped one; a configuration below it is
/// refused, never clamped.
pub const MIN_SERVED_CONTEXT_ATTENTION_INPUTS: u32 = 800_000;
/// The served-context floor of the revert table of `set`: [`MIN_SERVED_CONTEXT`] for the shipped
/// table, [`MIN_SERVED_CONTEXT_ATTENTION_INPUTS`] for the attention-inputs table.
pub const fn min_served_context(set: RevertSet) -> u32 {
    match set {
        RevertSet::Shipped => MIN_SERVED_CONTEXT,
        RevertSet::AttentionInputs => MIN_SERVED_CONTEXT_ATTENTION_INPUTS,
    }
}
/// The draft model's device bytes per rank with DFly2 on, before the cache opens: its weights
/// (`capacity_dfly_weights::DFLY_WEIGHT_BYTES`, 3,390,113,024 B: dense FP8 packs with `eh_proj` cast
/// to FP8, the absorbed `kv_b` banks, norms, sinks).
pub const DFLY_WEIGHT_BYTES: u64 = crate::forward_device::capacity_dfly_weights::DFLY_WEIGHT_BYTES;
/// The draft step's workspace the startup bound reserves with DFly2 on
/// (`capacity_dfly_weights::DFLY_WORKSPACE_RESERVE`, 340 MiB: the draft workspace and the sampler's
/// growth with DFly2's output rows).
pub const DFLY_WORKSPACE_RESERVE: u64 = crate::forward_device::capacity_dfly_weights::DFLY_WORKSPACE_RESERVE;
/// What DFly2's verify rows add before the cache opens: a verify request has 1 + K greedy rows
/// (`capacity::Options::output_rows`: 32 to 192 at 32 requests per rank), and the NN scratch holds per
/// output row the head input (6144 F32), the logits (120,832 F32), the iHC streams (4 x 6144 BF16), the
/// last MLP output (6144 BF16) and the post weights (4 F32), 569,360 B: at the largest K, 160 rows
/// more, 91,097,600 B (a smaller K takes less; the pool is sized for the largest).
pub const DFLY_VERIFY_ROW_BYTES: u64 = {
    use crate::hy4_contract::{HC_MULT, HIDDEN, VOCAB};
    let hc = HC_MULT as usize;
    let row = HIDDEN * 4 + VOCAB * 4 + hc * HIDDEN * 2 + HIDDEN * 2 + hc * 4;
    (32 * DFLY_DRAFTS * row) as u64
};
const _: () = assert!(DFLY_VERIFY_ROW_BYTES == 91_097_600);
/// The least KV pool per rank DFly2's own bytes leave ([`dfly_resident_tokens_formula`], without the
/// overflow reserve of more machine step rows): at least 1,000,000 tokens, in whole pages of 128
/// (1,000,064). A configuration whose formula lands below it is refused, never clamped. The pool of
/// a launch with the overflow reserve is held to [`MIN_SERVED_CONTEXT`] instead.
pub const DFLY_MIN_RESIDENT_TOKENS: u32 = 1_000_000_u32.div_ceil(128) * 128;
/// [`DFLY_MIN_RESIDENT_TOKENS`] with `bf16_attention_inputs` on: 800,000 tokens (whole pages of
/// 128), below which DFly2's own bytes may not take that table's pool (its formula gives 913,920).
/// Lowered for that table only; the shipped table keeps 1,000,064.
pub const DFLY_MIN_RESIDENT_TOKENS_ATTENTION_INPUTS: u32 = 800_000_u32.div_ceil(128) * 128;
/// The DFly2 pool floor of the revert table of `set` ([`DFLY_MIN_RESIDENT_TOKENS`],
/// [`DFLY_MIN_RESIDENT_TOKENS_ATTENTION_INPUTS`]).
pub const fn dfly_min_resident_tokens(set: RevertSet) -> u32 {
    match set {
        RevertSet::Shipped => DFLY_MIN_RESIDENT_TOKENS,
        RevertSet::AttentionInputs => DFLY_MIN_RESIDENT_TOKENS_ATTENTION_INPUTS,
    }
}
/// The bytes DFly2 adds to [`B200X8_RESIDENT_TOKENS`]'s formula: its weights and verify rows (before
/// the cache opens) and its workspace's reserve (in the startup bound), 3,837,726,464 B.
pub const DFLY_ADDED_BYTES: u64 = DFLY_WEIGHT_BYTES + DFLY_VERIFY_ROW_BYTES + DFLY_WORKSPACE_RESERVE;
/// [`B200X8_RESIDENT_TOKENS`]'s formula with [`DFLY_ADDED_BYTES`] added, rounded down to
/// [`KV_POOL_TIER`]: 1,006,080 with the 340 MiB reserve (1,008,000 without the verify rows). A
/// reserve of 617 MiB or less keeps it at or above [`DFLY_MIN_RESIDENT_TOKENS`].
pub const fn dfly_resident_tokens_formula() -> u32 {
    dfly_resident_tokens_formula_in(RevertSet::Shipped)
}
/// [`dfly_resident_tokens_formula`] under the revert table of `set` (913,920 with
/// `bf16_attention_inputs` on).
pub const fn dfly_resident_tokens_formula_in(set: RevertSet) -> u32 {
    round_to_tier(
        resident_tokens_for(
            crate::r5_native_dense::bf16_bank_extra_bytes_in(set) as u64 + DFLY_ADDED_BYTES,
            WORKSPACE_SAVINGS + EMPTY_CACHE_RETURNED,
        ),
        KV_POOL_TIER,
    )
}
/// The KV pool per rank of a speculative mode at `step_rows` machine step rows:
/// [`B200X8_RESIDENT_TOKENS`]'s formula with DFly2's bytes ([`DFLY_ADDED_BYTES`], on) and the
/// prefill layer's overflow block for the worst routing of `step_rows`
/// (`serve_scheduler::overflow_reserve_bytes`, none at 8,192) added, rounded down to
/// [`KV_POOL_TIER`]. The startup bound (`capacity::cache_upper_bound`) counts the same block, so
/// the block's allocation fits any round. The shipped revert table's ([`default_pool_in`] for either).
pub const fn default_pool(dfly: bool, step_rows: u32) -> u32 {
    default_pool_in(RevertSet::Shipped, dfly, step_rows)
}
/// [`default_pool`] under the revert table of `set`: its BF16 banks' bytes beyond the FP8 packs
/// (`r5_native_dense::bf16_bank_extra_bytes_in`) in the formula.
pub const fn default_pool_in(set: RevertSet, dfly: bool, step_rows: u32) -> u32 {
    round_to_tier(
        resident_tokens_for(
            crate::r5_native_dense::bf16_bank_extra_bytes_in(set) as u64
                + if dfly { DFLY_ADDED_BYTES } else { 0 }
                + crate::serve_scheduler::overflow_reserve_bytes(step_rows as usize),
            WORKSPACE_SAVINGS + EMPTY_CACHE_RETURNED,
        ),
        KV_POOL_TIER,
    )
}
/// `hw-b200x8`'s KV pool per rank with DFly2 on at its default 17,920 machine step rows
/// ([`default_pool`]): DFly2's bytes ([`dfly_resident_tokens_formula`], 1,005,696 alone) and the
/// overflow block of 147,456 expert-aligned rows (4,237,885,440 B) leave 917,120 tokens, a served
/// context of 917,110 at K = 5. With DFly2 off the pool stays [`B200X8_RESIDENT_TOKENS`].
pub const B200X8_DFLY_RESIDENT_TOKENS: u32 = default_pool(true, default_step_rows(true));
const _: () = assert!(
    B200X8_DFLY_RESIDENT_TOKENS.is_multiple_of(128) && B200X8_DFLY_RESIDENT_TOKENS <= B200X8_RESIDENT_TOKENS
);
const _: () = assert!(B200X8_RESIDENT_TOKENS == default_pool(false, default_step_rows(false)));
// DFly2's own bytes hold their floor (the build fails otherwise, as `dfly_default_pool` refuses
// such a start), and the default pool's served context holds its floor.
const _: () = assert!(dfly_resident_tokens_formula() >= DFLY_MIN_RESIDENT_TOKENS);
const _: () = assert!(B200X8_DFLY_RESIDENT_TOKENS - 2 * DFLY_DRAFTS as u32 >= MIN_SERVED_CONTEXT);
// The same two floors for the attention-inputs table, against its own default pool (less pooled
// prefill's cut, as `with_pooled_prefill` checks it), so a launch with the key on and the other
// defaults never meets the refusal.
const _: () = assert!(
    dfly_resident_tokens_formula_in(RevertSet::AttentionInputs)
        >= dfly_min_resident_tokens(RevertSet::AttentionInputs)
);
const _: () = assert!(
    default_pool_in(RevertSet::AttentionInputs, true, default_step_rows(true))
        - (crate::cp_plan::CP_SCRATCH_TOKENS + crate::cp_plan::CP_EXCHANGE_TOKENS) as u32
        - 2 * DFLY_DRAFTS as u32
        >= min_served_context(RevertSet::AttentionInputs)
);
const _: () = assert!(MIN_SERVED_CONTEXT_ATTENTION_INPUTS < MIN_SERVED_CONTEXT
    && DFLY_MIN_RESIDENT_TOKENS_ATTENTION_INPUTS < DFLY_MIN_RESIDENT_TOKENS);

/// The default pool with DFly2 on, [`B200X8_DFLY_RESIDENT_TOKENS`], or the refusal that names the
/// numbers when DFly2's own bytes take the pool below [`DFLY_MIN_RESIDENT_TOKENS`] (the floor is
/// never lowered). The shipped revert table's ([`dfly_default_pool_in`] for either).
pub fn dfly_default_pool() -> Result<u32, String> {
    dfly_default_pool_in(RevertSet::Shipped)
}

/// [`dfly_default_pool`] under the revert table of `set`, held to that table's floor
/// ([`dfly_min_resident_tokens`]).
pub fn dfly_default_pool_in(set: RevertSet) -> Result<u32, String> {
    dfly_pool_from(set, dfly_resident_tokens_formula_in(set))?;
    Ok(default_pool_in(set, true, default_step_rows(true)))
}

fn dfly_pool_from(set: RevertSet, formula: u32) -> Result<u32, String> {
    let floor = dfly_min_resident_tokens(set);
    if formula < floor {
        return Err(format!(
            "DFly2's default KV pool would be {formula} tokens per rank, below the floor of \
             {floor} (draft weights {DFLY_WEIGHT_BYTES} B, verify rows \
             {DFLY_VERIFY_ROW_BYTES} B, workspace reserve {DFLY_WORKSPACE_RESERVE} B, revert set {}): the start is \
             refused",
            set.name()
        ));
    }
    Ok(formula)
}

/// `defaults` with DFly2 on or off. On sets `dfly`, the draft depth `drafts` (K, 1 to
/// [`DFLY_DRAFTS`]; `None`: [`DFLY_DEFAULT_DRAFTS`]) and, unless `pool` names one, the DFly2 pool
/// ([`dfly_default_pool`], refused below the floor; never a larger pool than `defaults` had),
/// the same for every K. Off clears both, refuses a depth, and takes a named `pool`, or the off
/// pool [`B200X8_RESIDENT_TOKENS`] when `defaults` had DFly2's default pool (any other pool stays).
/// Either way `chunk_rows` and `step_rows` follow the mode ([`default_chunk_rows`],
/// [`default_step_rows`]) when they were the defaults of the mode `defaults` had (any other value
/// stays), and the default pool of the mode `defaults` had becomes the new mode's at its step rows
/// ([`default_pool`]). The verify graph and lookup drafts stay off (DFly2 refuses both).
pub fn with_dfly(mut defaults: Defaults, on: bool, drafts: Option<u8>, pool: Option<u32>) -> Result<Defaults, String> {
    let set = revert_set(&defaults);
    let default_pool_before = is_default_pool(&defaults);
    if defaults.chunk_rows == default_chunk_rows(defaults.dfly) {
        defaults.chunk_rows = default_chunk_rows(on);
    }
    if defaults.step_rows == default_step_rows(defaults.dfly) {
        defaults.step_rows = default_step_rows(on);
    }
    if on {
        let drafts = drafts.unwrap_or(DFLY_DEFAULT_DRAFTS);
        if !(1..=DFLY_DRAFTS).contains(&usize::from(drafts)) {
            return Err(format!("DFly2 takes 1 to {DFLY_DRAFTS} drafts per request and step, not {drafts}"));
        }
        dfly_default_pool_in(set)?;
        defaults.dfly = true;
        defaults.mtp_drafts = drafts;
        let dfly_pool = launch_default_pool(&defaults);
        defaults.resident_tokens = match pool {
            Some(pool) => pool,
            None if default_pool_before => dfly_pool,
            None => defaults.resident_tokens.min(dfly_pool),
        };
    } else {
        if let Some(drafts) = drafts {
            return Err(format!("{drafts} DFly2 drafts per request with speculative decoding off"));
        }
        defaults.dfly = false;
        defaults.mtp_drafts = 0;
        defaults.resident_tokens = match pool {
            Some(pool) => pool,
            None if default_pool_before => launch_default_pool(&defaults),
            None => defaults.resident_tokens,
        };
    }
    check_served_context(&defaults)?;
    Ok(defaults)
}

/// `defaults` with `step_rows` machine step rows (`None`: unchanged): one row per rank to 8 x 4,096
/// (`serve_scheduler::MAX_MACHINE_STEP_ROWS`); a default pool becomes the default pool at those
/// rows ([`default_pool_in`] its revert set), any other pool stays. Refused when the default pool's
/// served context falls below its floor ([`min_served_context`]: [`MIN_SERVED_CONTEXT`] as shipped).
pub fn with_step_rows(mut defaults: Defaults, step_rows: Option<u32>) -> Result<Defaults, String> {
    let Some(rows) = step_rows else { return Ok(defaults) };
    let range = crate::serve_scheduler::EP_RANKS..=crate::serve_scheduler::MAX_MACHINE_STEP_ROWS;
    if !range.contains(&(rows as usize)) {
        return Err(format!(
            "[scheduler] step_rows = {rows}: the rows of one step on all GPUs must be {} to {}",
            range.start(),
            range.end()
        ));
    }
    let default_pool_before = is_default_pool(&defaults);
    defaults.step_rows = rows;
    if default_pool_before {
        defaults.resident_tokens = launch_default_pool(&defaults);
    }
    check_served_context(&defaults)?;
    Ok(defaults)
}

/// A launch on its mode's default pool must serve at least its revert set's floor
/// ([`min_served_context`]: [`MIN_SERVED_CONTEXT`] as shipped, [`MIN_SERVED_CONTEXT_ATTENTION_INPUTS`]
/// with `bf16_attention_inputs`): the overflow reserve of its machine step rows may not take more.
fn check_served_context(defaults: &Defaults) -> Result<(), String> {
    let rows = defaults.step_rows;
    let floor = min_served_context(revert_set(defaults));
    if is_default_pool(defaults) && context_limit(defaults) < floor {
        return Err(format!(
            "[scheduler] step_rows = {rows}: the prefill overflow reserve for its worst routing ({} B, {} expert-aligned \
             rows) leaves a KV pool of {} tokens per rank, a served context of {}, below {floor}; lower step_rows",
            crate::serve_scheduler::overflow_reserve_bytes(rows as usize),
            crate::serve_scheduler::overflow_rows(rows as usize),
            defaults.resident_tokens,
            context_limit(defaults)
        ));
    }
    Ok(())
}

/// Slots of the scratch region each KV allocation keeps after the pool (0 with pooled prefill off).
pub const fn scratch_tokens(defaults: &Defaults) -> u32 {
    if defaults.pooled_prefill { crate::cp_plan::CP_SCRATCH_TOKENS as u32 } else { 0 }
}

/// Tokens the pool gives up with pooled prefill on: the scratch region and the exchange buffers'
/// share (0 off).
pub const fn pooled_cut_tokens(defaults: &Defaults) -> u32 {
    if defaults.pooled_prefill { (crate::cp_plan::CP_SCRATCH_TOKENS + crate::cp_plan::CP_EXCHANGE_TOKENS) as u32 } else { 0 }
}

/// Most rows of a step on one rank with Mega MoE on: one call of the fused kernel
/// (`r5_native_moe::MEGA_ROWS`).
pub const MEGA_MOE_ROWS: u32 = crate::r5_native_moe::MEGA_ROWS as u32;
/// Bytes Mega MoE adds on every rank before the KV pool opens: the symmetric buffer of 3,840
/// tokens (1,516,298,624 B), the kernel's scales of 78 routed banks (one exponent per 32 columns,
/// four times the release scales: 37,748,736 B a bank) and 64 MiB of slack.
pub const MEGA_MOE_ADDED_BYTES: u64 =
    1_516_298_624 + 78 * 4 * (32 * 4096 * 12 * 4 + 32 * 6144 * 4 * 4) + (64 << 20);
const _: () = assert!(MEGA_MOE_ADDED_BYTES == 4_527_808_896);
/// Tokens the pool gives up with Mega MoE on ([`MEGA_MOE_ADDED_BYTES`] in whole pool tiers,
/// 94,720; 0 off).
pub const fn mega_cut_tokens(defaults: &Defaults) -> u32 {
    if defaults.mega_moe { mega_cut_for() } else { 0 }
}

/// [`mega_cut_tokens`] with Mega MoE on.
const fn mega_cut_for() -> u32 {
    (MEGA_MOE_ADDED_BYTES.div_ceil(KV_BYTES_PER_TOKEN) as u32).div_ceil(KV_POOL_TIER) * KV_POOL_TIER
}

/// Whether `defaults` has the default pool of its switches and revert set ([`launch_default_pool`]).
pub const fn is_default_pool(defaults: &Defaults) -> bool {
    defaults.resident_tokens == launch_default_pool(defaults)
}

/// The default KV pool per rank of a launch with `defaults`' revert set ([`revert_set`]),
/// speculative mode, step rows, pooled prefill and Mega MoE ([`launch_default_pool_in`]).
pub const fn launch_default_pool(defaults: &Defaults) -> u32 {
    launch_default_pool_in(
        revert_set(defaults),
        defaults.dfly,
        defaults.step_rows,
        defaults.pooled_prefill,
        defaults.mega_moe,
    )
}

/// The default KV pool per rank of a launch with these switches: the released pool (the mode's
/// [`default_pool`] less the cut tokens of pooled prefill and Mega MoE, [`pooled_cut_tokens`],
/// [`mega_cut_tokens`]) or [`measured_pool`], whichever is smaller. The measured terms only ever
/// lower a released pool: the shipped default launch (DFly2 and pooled prefill on, Mega MoE off)
/// keeps 900,096 (the measured terms leave 905,600), and with Mega MoE on as well the pool is
/// 804,096, not 805,376. The shipped revert table's ([`launch_default_pool_in`] for either).
pub const fn launch_default_pool_for(dfly: bool, step_rows: u32, pooled: bool, mega: bool) -> u32 {
    launch_default_pool_in(RevertSet::Shipped, dfly, step_rows, pooled, mega)
}

/// [`launch_default_pool_for`] under the revert table of `set`.
pub const fn launch_default_pool_in(
    set: RevertSet,
    dfly: bool,
    step_rows: u32,
    pooled: bool,
    mega: bool,
) -> u32 {
    let mut released = default_pool_in(set, dfly, step_rows);
    if pooled {
        released -= (crate::cp_plan::CP_SCRATCH_TOKENS + crate::cp_plan::CP_EXCHANGE_TOKENS) as u32;
    }
    if mega {
        released -= mega_cut_for();
    }
    let measured = measured_pool_in(set, dfly, step_rows, pooled, mega);
    if measured < released { measured } else { released }
}

/// What [`measured_pool`] takes from a launch's released pool (0 when the released pool keeps
/// [`KV_POOL_MARGIN`] by the measured terms), with its switches; 0 for a named pool.
pub const fn measured_cut_tokens(defaults: &Defaults) -> u32 {
    if !is_default_pool(defaults) {
        return 0;
    }
    let mut released = default_pool_in(revert_set(defaults), defaults.dfly, defaults.step_rows);
    released -= pooled_cut_tokens(defaults) + mega_cut_tokens(defaults);
    released - defaults.resident_tokens
}

/// The largest KV pool per rank, in whole tiers ([`KV_POOL_TIER`]), that keeps [`KV_POOL_MARGIN`]
/// of slack by the measured terms (the table above [`MEASURED_BASE_SHORTFALL`]) for the shipped
/// revert table (`weights::BF16_REVERT`). Not capped by the cut tokens: [`launch_default_pool_for`]
/// takes the smaller of this and the released pool.
pub const fn measured_pool(dfly: bool, step_rows: u32, pooled: bool, mega: bool) -> u32 {
    measured_pool_in(RevertSet::Shipped, dfly, step_rows, pooled, mega)
}

/// [`measured_pool`] under the revert table of `set`: its banks' bytes beyond the FP8 packs
/// (`r5_native_dense::bf16_bank_extra_bytes_in`) and [`BF16_BANK_MEASURED_EXTRA`] for every bank
/// beyond [`MEASURED_TABLE`]'s, with the measured base, DFly2, overflow, pooled prefill and Mega MoE
/// terms.
pub const fn measured_pool_in(
    set: RevertSet,
    dfly: bool,
    step_rows: u32,
    pooled: bool,
    mega: bool,
) -> u32 {
    let added = measured_added_in(set, dfly, step_rows, pooled, mega);
    round_to_tier(resident_tokens_for(added, WORKSPACE_SAVINGS + EMPTY_CACHE_RETURNED), KV_POOL_TIER)
}

/// The bytes [`measured_pool_in`] adds to [`VISION_ON_BOUND_AT_1M`] (beside [`KV_POOL_MARGIN`]):
/// the banks of the table of `set` and their measured extra, the measured base, and each switch's
/// measured term.
pub const fn measured_added_in(
    set: RevertSet,
    dfly: bool,
    step_rows: u32,
    pooled: bool,
    mega: bool,
) -> u64 {
    use crate::r5_native_dense::{bf16_bank_count_in_table, bf16_bank_extra_bytes_in};
    let extra_banks =
        bf16_bank_count_in_table(set.table()).saturating_sub(bf16_bank_count_in_table(MEASURED_TABLE)) as u64;
    bf16_bank_extra_bytes_in(set) as u64
        + extra_banks * BF16_BANK_MEASURED_EXTRA
        + MEASURED_BASE_SHORTFALL
        + if dfly { DFLY_MEASURED_BYTES } else { 0 }
        + crate::serve_scheduler::overflow_reserve_bytes(step_rows as usize)
        + if pooled { POOLED_MEASURED_BYTES } else { 0 }
        + if mega { MEGA_MEASURED_BYTES[dfly as usize] } else { 0 }
}

/// The revert set a launch with `defaults` serves ([`Defaults::bf16_attention_inputs`]).
pub const fn revert_set(defaults: &Defaults) -> RevertSet {
    RevertSet::of(defaults.bf16_attention_inputs)
}

/// `defaults` with the BF16 attention inputs on or off ([`Defaults::bf16_attention_inputs`]): the
/// revert set every pool of the launch is sized for and every worker serves. Applied first, before
/// the speculative mode, the step rows, pooled prefill and Mega MoE choose the pool. A default pool
/// (of any mode, less pooled prefill's and Mega MoE's cuts) becomes the new set's default pool; any
/// other pool stays as named. On refuses a launch whose default pool falls below the
/// attention-inputs table's floors ([`dfly_min_resident_tokens`], [`min_served_context`] of the pool
/// before Mega MoE's cut, as [`with_mega_moe`] leaves it), never clamping it; off restores the shipped
/// table and its floors.
pub fn with_bf16_attention_inputs(mut defaults: Defaults, on: bool) -> Result<Defaults, String> {
    if defaults.bf16_attention_inputs == on {
        return Ok(defaults);
    }
    let default_pool_before = is_default_pool(&defaults);
    defaults.bf16_attention_inputs = on;
    let set = revert_set(&defaults);
    if default_pool_before {
        let cut = pooled_cut_tokens(&defaults) + mega_cut_tokens(&defaults);
        let pool = default_pool_in(set, defaults.dfly, defaults.step_rows);
        if pool <= cut {
            return Err(format!(
                "[scheduler] bf16_attention_inputs: a default KV pool of {pool} tokens per rank cannot give up the \
                 {cut} tokens pooled prefill and Mega MoE take"
            ));
        }
        defaults.resident_tokens = launch_default_pool(&defaults);
    }
    if defaults.dfly {
        dfly_default_pool_in(set).map_err(|e| format!("[scheduler] bf16_attention_inputs: {e}"))?;
    }
    // The floor holds the pool before Mega MoE's cut, as everywhere else ([`with_mega_moe`]): a
    // default pool is checked at the default pool with Mega MoE off.
    let mut before_mega = Defaults { mega_moe: false, ..defaults.clone() };
    if default_pool_before {
        before_mega.resident_tokens = launch_default_pool(&before_mega);
    }
    check_served_context(&before_mega)?;
    Ok(defaults)
}

/// `defaults` with Mega MoE on or off ([`Defaults::mega_moe`]), applied last, after the
/// speculative mode, the step rows, the chunk rows and pooled prefill have chosen the pool: on
/// takes the bytes it adds out of the pool (named or default, [`mega_cut_tokens`]); off changes
/// nothing. On needs every step in the extend mode (`batch_invariant`), no verify graph and at
/// most [`MEGA_MOE_ROWS`] rows per rank and step. The default pool was held to
/// [`MIN_SERVED_CONTEXT`] before this cut; with Mega MoE on the served context is lower by the
/// cut, which this switch accepts. A default pool becomes the default pool with Mega MoE on
/// ([`launch_default_pool`]): the cut, and what the measured terms take beyond it (804,086 tokens
/// served with pooled prefill on); a named pool loses the cut alone.
pub fn with_mega_moe(mut defaults: Defaults, on: bool) -> Result<Defaults, String> {
    if !on || defaults.mega_moe {
        return Ok(defaults);
    }
    if !defaults.batch_invariant || defaults.verify_graph {
        return Err("[scheduler] mega_moe needs batch_invariant = true and no verify graph: every step runs the fused \
                    kernel eagerly"
            .to_owned());
    }
    if defaults.chunk_rows > MEGA_MOE_ROWS {
        return Err(format!(
            "[scheduler] mega_moe takes at most {MEGA_MOE_ROWS} rows of a step on a rank; chunk_rows = {}",
            defaults.chunk_rows
        ));
    }
    let default_pool_before = is_default_pool(&defaults);
    defaults.mega_moe = true;
    let cut = mega_cut_tokens(&defaults);
    if defaults.resident_tokens <= cut {
        return Err(format!(
            "[scheduler] mega_moe: a KV pool of {} tokens per rank cannot give up the symmetric buffer and the \
             kernel's scales ({cut} tokens)",
            defaults.resident_tokens
        ));
    }
    defaults.resident_tokens =
        if default_pool_before { launch_default_pool(&defaults) } else { defaults.resident_tokens - cut };
    Ok(defaults)
}

/// `defaults` with pooled prefill on or off ([`Defaults::pooled_prefill`]), applied after the
/// speculative mode and the step rows have chosen the pool: on takes the scratch region and the
/// exchange buffers' share out of the pool (named or default, [`pooled_cut_tokens`]), so the
/// device allocations stay as large as off; off changes nothing. A pool no larger than that is
/// refused, and the default pool is held to [`MIN_SERVED_CONTEXT`] as without it.
pub fn with_pooled_prefill(mut defaults: Defaults, on: bool) -> Result<Defaults, String> {
    if !on || defaults.pooled_prefill {
        return Ok(defaults);
    }
    let cut = (crate::cp_plan::CP_SCRATCH_TOKENS + crate::cp_plan::CP_EXCHANGE_TOKENS) as u32;
    if defaults.resident_tokens <= cut {
        return Err(format!(
            "[scheduler] pooled_prefill: a KV pool of {} tokens per rank cannot give up the scratch region and the \
             exchange buffers ({cut} tokens)",
            defaults.resident_tokens
        ));
    }
    let default_pool_before = is_default_pool(&defaults);
    defaults.pooled_prefill = true;
    defaults.resident_tokens =
        if default_pool_before { launch_default_pool(&defaults) } else { defaults.resident_tokens - cut };
    check_served_context(&defaults)?;
    Ok(defaults)
}

/// `defaults` (with DFly2 on or off, [`with_dfly`]) with DFly2's backlog-gated depth
/// ([`Defaults::prefill_drafts`], [`Defaults::backlog_tokens`]): `drafts`, 0 to K, or `None` for
/// [`DFLY_DEFAULT_PREFILL_DRAFTS`] (at most K), and `backlog` tokens, or `None` for
/// [`DFLY_DEFAULT_BACKLOG_TOKENS`]. Off, either is refused.
pub fn with_backlog_drafts(mut defaults: Defaults, drafts: Option<u8>, backlog: Option<u32>) -> Result<Defaults, String> {
    if !defaults.dfly {
        if let Some(drafts) = drafts {
            return Err(format!("{drafts} DFly2 prefill drafts per request with speculative decoding off"));
        }
        if let Some(backlog) = backlog {
            return Err(format!("a DFly2 backlog of {backlog} tokens with speculative decoding off"));
        }
        defaults.prefill_drafts = DFLY_DEFAULT_PREFILL_DRAFTS;
        defaults.backlog_tokens = DFLY_DEFAULT_BACKLOG_TOKENS;
        return Ok(defaults);
    }
    defaults.backlog_tokens = backlog.unwrap_or(DFLY_DEFAULT_BACKLOG_TOKENS);
    let k = defaults.mtp_drafts;
    // A no-op at the default 0; it holds a raised default to a smaller K.
    #[allow(clippy::unnecessary_min_or_max)]
    let default = DFLY_DEFAULT_PREFILL_DRAFTS.min(k);
    defaults.prefill_drafts = match drafts {
        Some(drafts) if drafts > k => {
            return Err(format!("DFly2 takes 0 to {k} prefill drafts per request (its K), not {drafts}"));
        }
        Some(drafts) => drafts,
        None => default,
    };
    Ok(defaults)
}

/// Positions a request reserves past its prompt and new tokens under `defaults`: DFly2's 2K
/// (`serve_scheduler::reservation_extra_dfly`), MTP's `2k - 2` (`serve_scheduler::reservation_extra`),
/// none without drafts. Every worker reports it in its ready event and the front end admits with it.
pub fn reservation_extra(defaults: &Defaults) -> u32 {
    if defaults.dfly {
        crate::serve_scheduler::reservation_extra_dfly(usize::from(defaults.mtp_drafts), 0)
    } else {
        crate::serve_scheduler::reservation_extra(usize::from(defaults.mtp_drafts), 0)
    }
}

/// The longest request (prompt plus new tokens) a launch with `defaults` holds: the model's
/// context, capped by the pool less [`reservation_extra`] (a request reserves whole pages for its
/// prompt, its new tokens and that extra, `serve_scheduler::reservation`, and the pool is whole
/// pages, so a request fits exactly when prompt + new + extra is at most the pool). With DFly2 on
/// its default pool: 1,005,686 at K = 5, 1,005,690 at K = 3; off, 1,048,576.
pub fn context_limit(defaults: &Defaults) -> u32 {
    (crate::serve_wire::MODEL_CONTEXT as u32).min(defaults.resident_tokens.saturating_sub(reservation_extra(defaults)))
}

/// The line every launch logs once: the speculative mode, its draft depth K (0 off), its prefill
/// drafts and backlog (with DFly2 on), the KV pool per rank, the served context limit (`context`
/// tokens), the machine step rows and the overflow reserve they take.
pub fn pool_line(defaults: &Defaults, context: u32) -> String {
    let mut line = json!({
        "speculative": if defaults.dfly { "dfly" } else { "off" },
        "resident_tokens": defaults.resident_tokens,
        "context_limit": context,
        "drafts": if defaults.dfly { defaults.mtp_drafts } else { 0 },
        "step_rows": defaults.step_rows,
        "overflow_reserve": crate::serve_scheduler::overflow_reserve_bytes(defaults.step_rows as usize),
    });
    if defaults.dfly {
        line["prefill_drafts"] = json!(defaults.prefill_drafts);
        line["backlog_tokens"] = json!(defaults.backlog_tokens);
    }
    if defaults.pooled_prefill {
        line["pooled_prefill"] = json!(true);
        line["scratch_tokens"] = json!(scratch_tokens(defaults));
        line["exchange_tokens"] = json!(crate::cp_plan::CP_EXCHANGE_TOKENS);
    }
    if defaults.mega_moe {
        line["mega_moe"] = json!(true);
        line["mega_moe_tokens"] = json!(mega_cut_tokens(defaults));
    }
    let measured = measured_cut_tokens(defaults);
    if measured > 0 {
        line["measured_cut_tokens"] = json!(measured);
    }
    if defaults.bf16_attention_inputs {
        line["bf16_attention_inputs"] = json!(true);
    }
    format!("HY4_KV_POOL {line}")
}

/// The layer dump's switch, as every worker reads it (`capacity_layer_dump`): the dump is on in a
/// worker whose environment has it.
pub const LAYER_DUMP_ENV: &str = "HY4_CAPACITY_LAYER_DUMP";

/// The pool of a launch whose workers run the layer dump, DFly2 off: [`B200X8_RESIDENT_TOKENS`]'s
/// formula, measured return and tier without [`COMBINE_SOURCE_SAVING`], which the dump does not
/// free. It keeps the margin above the vision-on bound as the default does.
pub const fn layer_dump_resident_tokens() -> u32 {
    layer_dump_resident_tokens_with(false, default_step_rows(false))
}
const _: () = assert!(layer_dump_resident_tokens() <= B200X8_RESIDENT_TOKENS);

/// [`layer_dump_resident_tokens`] with DFly2 on or off at `step_rows`: on, DFly2's bytes
/// ([`DFLY_ADDED_BYTES`]) count as in [`default_pool`], and so does the overflow reserve of the step
/// rows. A diagnostic pool: no floor is applied to it.
pub const fn layer_dump_resident_tokens_with(dfly: bool, step_rows: u32) -> u32 {
    layer_dump_resident_tokens_in(RevertSet::Shipped, dfly, step_rows)
}
/// [`layer_dump_resident_tokens_with`] under the revert table of `set`.
pub const fn layer_dump_resident_tokens_in(set: RevertSet, dfly: bool, step_rows: u32) -> u32 {
    round_to_tier(
        resident_tokens_for(
            crate::r5_native_dense::bf16_bank_extra_bytes_in(set) as u64
                + if dfly { DFLY_ADDED_BYTES } else { 0 }
                + crate::serve_scheduler::overflow_reserve_bytes(step_rows as usize),
            WORKSPACE_SAVINGS - COMBINE_SOURCE_SAVING + EMPTY_CACHE_RETURNED,
        ),
        KV_POOL_TIER,
    )
}
const _: () = assert!(layer_dump_resident_tokens_with(true, default_step_rows(true)) <= B200X8_DFLY_RESIDENT_TOKENS);

/// Whether the workers of a launch from `inherited` get the layer dump's switch ([`worker_env`]
/// passes it only when an inherit list names it and it is set).
pub fn layer_dump_reaches_workers(layout: &Layout, inherited: &[(String, String)]) -> bool {
    worker_env(layout, 0, inherited).iter().any(|(k, _)| k == LAYER_DUMP_ENV)
}

/// `defaults` for a launch whose workers run the layer dump: the pool down to
/// [`layer_dump_resident_tokens_with`] its DFly2 mode (never up). The `HY4_LAYER_DUMP_POOL` line it
/// returns names the tokens given up and the bytes the shared combine source would have freed.
pub fn yield_pool_to_layer_dump(defaults: &mut Defaults) -> String {
    let before = defaults.resident_tokens;
    defaults.resident_tokens =
        before.min(layer_dump_resident_tokens_in(revert_set(defaults), defaults.dfly, defaults.step_rows));
    format!(
        "HY4_LAYER_DUMP_POOL {}",
        json!({
            "resident_tokens": defaults.resident_tokens,
            "default": before,
            "given_up": before - defaults.resident_tokens,
            "combine_source_bytes": COMBINE_SOURCE_SAVING,
        })
    )
}

/// `hw-b200x8`: the official stage options (`tmp/r11d/stage.sh`, the tuning wrap-up report).
/// Whether hy4-serve turns pooled prefill on when `[scheduler] pooled_prefill` is not set: on from
/// 2026-12-08. [`B200X8`] keeps `pooled_prefill: false`, the pool before the cut, and the launch
/// takes the cut ([`with_pooled_prefill`]), so a launch with Mega MoE off (the default) serves 900,086 tokens per
/// request (917,110 with the key `false`; a launch with Mega MoE on also takes its cut). A start without room for the exchange serves on the same pool
/// with pooled steps off.
pub const POOLED_PREFILL_BY_DEFAULT: bool = true;

/// Mega MoE's default: off ([`Defaults::mega_moe`]), so the default launch serves 900,086 tokens per
/// request and its outputs are bitwise those of the 2026.12.7 configuration together with
/// `ihc_hpc` off. [`B200X8`] keeps `mega_moe: false`, the pool before the cut; with the key `true`
/// the launch takes the cut ([`with_mega_moe`]) and serves 804,086 tokens. The key on runs Mega MoE where it can
/// serve: with `batch_invariant = false`, or with a named `chunk_rows` above [`MEGA_MOE_ROWS`], the
/// launch runs without it. Speculation off's larger default chunk (4,096 rows) is capped at
/// [`MEGA_MOE_ROWS`] while Mega MoE is on.
pub const MEGA_MOE_BY_DEFAULT: bool = false;

pub use inferground_cache::host_size::{read_host_memory, HostMemory};

/// A host tier size the user gave, as a launch pins it ([`fit_host_tier`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FittedHostTier {
    /// Bytes for the whole server (split evenly over the ranks); 0: the tier is off.
    pub bytes: u64,
    /// The host's free memory it was fitted to (`HostMemory::available`); `None` when unreadable.
    pub available: Option<u64>,
    /// The start-up line: the size and, when it shrank or is off, why.
    pub note: String,
}

/// A host tier size the user gave (`--kv-host-cache-size <size>`, `requested` bytes for the
/// whole server) fitted to the host's free memory `memory`: the size, or what is left after the
/// server's own `reserve` (hy4-serve's `HOST_MEMORY_RESERVE`) and the floor the rest of the host
/// keeps (`host_size::FLOOR`, 64 GiB), whichever is smaller; off below `host_size::MIN_TOTAL`
/// (8 GiB). So a size larger than the host can spare (1536G, the size measured for long
/// conversations, on a host where another job holds memory) shrinks instead of pinning the
/// host's last memory. Unlike `auto` (`host_size::auto_host_tier`: at most 512 GiB, and half of
/// what is left) it may take all of what is left, up to the size. When the free memory cannot
/// be read the size is pinned as given. A size that then fails to pin is retried at half and a
/// quarter on its rank, and the rank runs without the tier after that
/// (`capacity_service::pin_first`).
pub fn fit_host_tier(requested: u64, memory: std::io::Result<HostMemory>, reserve: u64) -> FittedHostTier {
    use inferground_cache::host_size::{FLOOR, MIN_TOTAL};
    let gib = |b: u64| format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64);
    let ranks = RANKS as u64;
    let memory = match memory {
        Ok(memory) => memory,
        Err(e) => {
            return FittedHostTier {
                bytes: requested,
                available: None,
                note: format!(
                    "the host KV tier: {} ({} per rank) as given; the host's free memory cannot be read: {e}",
                    gib(requested),
                    gib(requested / ranks)
                ),
            }
        }
    };
    let available = memory.available();
    let left = available.saturating_sub(reserve).saturating_sub(FLOOR);
    let bytes = requested.min(left);
    let budget = format!("{} free, less {} for the server and {} for the rest of the host", gib(available), gib(reserve), gib(FLOOR));
    if bytes < MIN_TOTAL {
        return FittedHostTier {
            bytes: 0,
            available: Some(available),
            note: format!(
                "the host KV tier ({}) is off: {} would fit ({budget}), below {}",
                gib(requested),
                gib(bytes),
                gib(MIN_TOTAL)
            ),
        };
    }
    let note = if bytes < requested {
        format!(
            "the host KV tier shrinks from {} to {} ({} per rank) to fit the host's memory ({budget})",
            gib(requested),
            gib(bytes),
            gib(bytes / ranks)
        )
    } else {
        format!("the host KV tier: {} ({} per rank; {budget})", gib(bytes), gib(bytes / ranks))
    };
    FittedHostTier { bytes, available: Some(available), note }
}

pub const B200X8: Defaults = Defaults {
    active_per_rank: 32,
    // The default speculative mode's rows per step ([`default_chunk_rows`]).
    chunk_rows: default_chunk_rows(DFLY_BY_DEFAULT),
    // The default speculative mode's pool at its machine step rows ([`default_pool`]).
    resident_tokens: launch_default_pool_for(DFLY_BY_DEFAULT, default_step_rows(DFLY_BY_DEFAULT), false, false),
    score_bytes: 536_870_912,
    // Hy4 has no MTP layer, so the MTP drafts, verify graphs and history-lookup drafts (which
    // ride MTP verify steps) inherited from GLM-5.3 cannot run; with DFly2 on, `mtp_drafts` is
    // its draft depth K.
    mtp_drafts: if DFLY_BY_DEFAULT { DFLY_DEFAULT_DRAFTS } else { 0 },
    // DFly2 (Hy4's speculative decoding): on by default ([`DFLY_BY_DEFAULT`], [`with_dfly`]).
    dfly: DFLY_BY_DEFAULT,
    prefill_drafts: DFLY_DEFAULT_PREFILL_DRAFTS,
    backlog_tokens: DFLY_DEFAULT_BACKLOG_TOKENS,
    // The default speculative mode's machine step rows ([`default_step_rows`]).
    step_rows: default_step_rows(DFLY_BY_DEFAULT),
    verify_graph: false,
    policy: "prefill_first",
    // No prefill delay, as SGLang's official recipe runs without its PrefillDelayer. User
    // decision 2026-11-22 on two A/B rounds on 8xB200 (the off arm measured as 1, which delays
    // nothing): against 30, c16 TTFT p50 593 -> 70 ms, c64 274 -> 84 ms, perf.official -0.1 %,
    // TPOT +6 %. `[scheduler] prefill_delay = 30` keeps the earlier behaviour.
    prefill_delay: None,
    mixed_steps: true,
    lookup_drafts: false,
    // Off for ig-hy4-serve and the measured stages; hy4-serve's built-in default configuration
    // turns it on for `inferground serve`.
    prefix_cache: false,
    // The server's `--kv-host-cache-size` and disk options replace these at launch.
    host_cache_bytes: 0,
    disk_cache: None,
    host_cache_origin: None,
    batch_invariant: true,
    // Text and image: the first release serves both.
    vision: true,
    // On by default from 2026-12-07: share_qkv_gate_quant and static_sparse_decode keep the
    // bits. ihc_hpc changes them at rounding level and is off by default, as Mega MoE is, so the
    // default outputs are bitwise those of the 2026.12.7 configuration.
    share_qkv_gate_quant: true,
    static_sparse_decode: true,
    ihc_hpc: false,
    pooled_prefill: false,
    mega_moe: false,
    // The shipped revert table (`weights::BF16_REVERT`); `[scheduler] bf16_attention_inputs = true`
    // serves the attention-inputs table ([`with_bf16_attention_inputs`]).
    bf16_attention_inputs: false,
    sync_timeout_ms: 120_000,
    queue_capacity: 256,
    request_timeout: Duration::from_secs(1500),
    ready_timeout: Duration::from_secs(500),
    hold_submissions: 0,
};

/// An `on|off` launch switch (`ig-hy4-serve --stage-manifest`'s `--prefix-cache`,
/// `--batch-invariant`): absent keeps the compiled-in default; any other value is refused.
pub fn on_off(option: &str, value: Option<&str>, default: bool) -> Result<bool, String> {
    match value {
        None => Ok(default),
        Some("on") => Ok(true),
        Some("off") => Ok(false),
        Some(other) => Err(format!("{option} takes on or off, not {other}")),
    }
}

/// `ig-hy4-serve --stage-manifest`'s `--hold-submissions N` ([`Defaults::hold_submissions`]):
/// absent or 0 keeps the gate off. N is decimal digits and at most what the front end admits
/// at once (every rank's running slots plus the queue): a larger gate would never open.
pub fn hold_count(value: Option<&str>, defaults: &Defaults) -> Result<usize, String> {
    let Some(text) = value else { return Ok(0) };
    let count = match text.parse::<usize>() {
        Ok(count) if text.bytes().all(|b| b.is_ascii_digit()) => count,
        _ => return Err(format!("--hold-submissions takes a count of requests, not {text}")),
    };
    let capacity = defaults.active_per_rank as usize * RANKS + defaults.queue_capacity;
    if count > capacity {
        return Err(format!(
            "--hold-submissions {count} exceeds the {capacity} requests the front end admits at once; the gate would never open"
        ));
    }
    Ok(count)
}

/// A bundle directory and the SHA-256 of its `manifest.json`, as the worker checks it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bundle {
    pub directory: PathBuf,
    pub manifest_sha256: String,
}

/// Where every runtime artifact of one build lives (the artifact layout: K artifacts next to the binary, W
/// artifacts under the cache directory). Paths are absolute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub checkpoint: PathBuf,
    pub dense: Bundle,
    pub norm: Bundle,
    pub head: Bundle,
    pub router: Bundle,
    pub moe: Bundle,
    pub prefill: Bundle,
    /// The P3 stage A kernel group (`stage-a`): the output gate's sigmoid-mul, then the iHC.
    pub stage_a: Bundle,
    pub leaves: PathBuf,
    pub fp8: PathBuf,
    pub sdk: PathBuf,
    pub rope: PathBuf,
    pub projection: PathBuf,
    /// DeepGEMM and DeepEP JIT caches, frozen at build time (the worker refuses compilers).
    pub deepgemm_cache: PathBuf,
    pub deepep_cache: PathBuf,
    /// `LD_PRELOAD` of every worker, in order (the compiler-refusal guard first).
    pub preloads: Vec<PathBuf>,
    pub library_directories: Vec<PathBuf>,
    /// The NCCL library whose unique id the front end creates.
    pub nccl_library: PathBuf,
    /// Where the moe bundle's DeepGEMM provider and DeepEP transport find their packages.
    /// `None`: the moe manifest names them (a measured stage); an installed build's moe
    /// manifest carries no host path, so the launcher passes them (`MOE_ROOTS`).
    pub roots: Option<RuntimeRoots>,
    /// The guard's table of accepted commands (`HY4_GUARD_TABLE`), written by
    /// [`stage_installed`]; `None` for a measured stage, whose guard has its table built in.
    pub guard_table: Option<PathBuf>,
    /// The vision tower's kernel group ([`VIT_GROUP`]). An installed build names where the build
    /// installs it, present or not: only a launch with image input on needs it, and
    /// [`check_vision`] refuses one without it. A measured stage names the manifest's optional
    /// `artifacts.vit`; `None` when it has none.
    pub vit: Option<PathBuf>,
    /// The hpc iHC kernel group ([`IHC_GROUP`]). An installed build names where the build installs
    /// it, present or not: only a launch with [`Defaults::ihc_hpc`] on needs it ([`launch_ihc`]
    /// refuses one without it; each worker checks and opens it). A measured stage names the
    /// manifest's optional `artifacts.ihc`.
    pub ihc: Option<PathBuf>,
}

/// Dependency roots of the moe bundle (see [`Layout::roots`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimeRoots {
    /// The DeepGEMM provider package (`deep_gemm/`: `_C.so` and its JIT headers).
    pub deepgemm: PathBuf,
    /// DeepEP's JIT headers (`include/`).
    pub deep_ep: PathBuf,
    /// NCCL headers and library (`include/`, `lib/`).
    pub nccl: PathBuf,
    /// The toolkit directory DeepGEMM and DeepEP are given. Only `bin/nvcc` and
    /// `bin/cuobjdump` must exist and be executable; the guard answers the two commands they
    /// issue, so neither runs. An installed build gets a placeholder toolkit in its run
    /// directory ([`stage_installed`]); no host CUDA toolkit is needed.
    pub cuda: PathBuf,
}

/// The moe manifest key of each root and the worker variable that carries it when the
/// manifest does not.
pub const MOE_ROOTS: [(&str, &str); 4] = [
    ("deepgemm_root", "HY4_MOE_DEEPGEMM_ROOT"),
    ("deep_ep_root", "HY4_MOE_DEEP_EP_ROOT"),
    ("nccl_root", "HY4_MOE_NCCL_ROOT"),
    ("cuda_root", "HY4_MOE_CUDA_ROOT"),
];

impl RuntimeRoots {
    fn env(&self) -> [(&'static str, String); 5] {
        let s = |p: &Path| p.display().to_string();
        [
            (MOE_ROOTS[0].1, s(&self.deepgemm)),
            (MOE_ROOTS[1].1, s(&self.deep_ep)),
            (MOE_ROOTS[2].1, s(&self.nccl)),
            (MOE_ROOTS[3].1, s(&self.cuda)),
            // deep_jit looks for its toolkit in CUDA_HOME first (find_cuda_toolkit).
            ("CUDA_HOME", s(&self.cuda)),
        ]
    }
}

/// `nvcc --version` of the toolkit the frozen DeepGEMM cache was built with (each entry's
/// `compiler_info.version`), part of every DeepGEMM cache key. The workers never run nvcc:
/// the guard (`native/guard/r5-nvcc-version.inc`) answers the version query with these bytes.
pub const NVCC_VERSION: &str = "nvcc: NVIDIA (R) Cuda compiler driver\n\
Copyright (c) 2005-2025 NVIDIA Corporation\n\
Built on Wed_Aug_20_01:58:59_PM_PDT_2025\n\
Cuda compilation tools, release 13.0, V13.0.88\n\
Build cuda_13.0.r13.0/compiler.36424714_0\n";

/// DeepEP's JIT cache digest (`csrc/utils/hash.hpp`): two seeded FNV-1a 64 passes, each with
/// a splitmix64 finish, as 32 lowercase hex digits.
pub fn deepep_digest(data: &[u8]) -> String {
    let mut out = String::with_capacity(32);
    for seed in [0xc6a4_a793_5bd1_e995u64, 0x9e37_79b9_7f4a_7c15] {
        let mut state = seed;
        for &byte in data {
            state = (state ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        state = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        out += &format!("{:016x}", state ^ (state >> 31));
    }
    out
}

/// The cache key DeepEP gives the kernel `name` with source `code` when opened with these
/// roots (`csrc/jit/compiler.hpp`: `name $$ signature $$ flags $$ code`). The flags name the
/// NCCL and DeepEP include directories by absolute path, so the key follows the install; the
/// signature is the frozen nvcc identity the guard serves (13.0) and the arch is B200's.
pub fn deepep_key(name: &str, deep_ep_root: &Path, nccl_root: &Path, code: &[u8]) -> String {
    let flags = format!(
        "-std=c++20 --diag-suppress=39,161,174,177,186,940,3012 --ptxas-options=--register-usage-level=10 \
         -I {}/include -I{}/include --gpu-architecture=sm_100f \
         --compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi -O3 \
         --expt-relaxed-constexpr --expt-extended-lambda",
        nccl_root.display(),
        deep_ep_root.display()
    );
    let mut text = Vec::with_capacity(name.len() + flags.len() + code.len() + 16);
    for (i, part) in [name.as_bytes(), b"NVCC13.0", flags.as_bytes(), code].iter().enumerate() {
        if i > 0 {
            text.extend_from_slice(b"$$");
        }
        text.extend_from_slice(part);
    }
    deepep_digest(&text)
}

/// Prepares the run directory of an installed layout: the guard (`guard` bytes, built from
/// `native/guard/no_compile.c`) and its table, and the DeepEP cache under the keys of this
/// install (each entry a link to the shipped one). Returns the layout the workers get: the
/// guard preloaded first, EP_JIT_CACHE_DIR in the run directory, HY4_GUARD_TABLE set.
pub fn stage_installed(layout: &Layout, run_dir: &Path, guard: &[u8]) -> Result<Layout, String> {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let roots = layout.roots.as_ref().ok_or("only an installed layout is staged")?;
    let io = |what: &str, e: std::io::Error| format!("staging {what}: {e}");
    let guard_dir = run_dir.join("guard");
    std::fs::create_dir_all(&guard_dir).map_err(|e| io("the guard directory", e))?;
    let guard_path = guard_dir.join("no-compile.so");
    std::fs::write(&guard_path, guard).map_err(|e| io("the guard", e))?;
    std::fs::set_permissions(&guard_path, std::fs::Permissions::from_mode(0o755)).map_err(|e| io("the guard", e))?;
    // The placeholder toolkit: DeepGEMM and DeepEP only check that these two exist and are
    // executable; the guard answers their commands, and seccomp refuses any exec.
    let toolkit = run_dir.join("cuda-identity");
    std::fs::create_dir_all(toolkit.join("bin")).map_err(|e| io("the toolkit placeholder", e))?;
    for tool in ["nvcc", "cuobjdump"] {
        let path = toolkit.join("bin").join(tool);
        std::fs::write(&path, format!("#!/bin/sh\necho \"{tool}: placeholder of the Hy4 workers, which never compile\" >&2\nexit 1\n"))
            .map_err(|e| io("the toolkit placeholder", e))?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).map_err(|e| io("the toolkit placeholder", e))?;
    }
    // Both spellings DeepGEMM and DeepEP may build the nvcc path from: as given and resolved.
    let mut cuda = vec![toolkit.clone()];
    if let Ok(real) = toolkit.canonicalize() {
        if real != toolkit {
            cuda.push(real);
        }
    }
    let mut table = String::new();
    for c in &cuda {
        table += &format!("version\t{}/bin/nvcc --version 2>&1\n", c.display());
    }
    let manifest_path = layout.deepep_cache.join("manifest.json");
    let manifest: Value = serde_json::from_slice(&std::fs::read(&manifest_path).map_err(|e| io("the DeepEP manifest", e))?)
        .map_err(|e| format!("DeepEP manifest {}: {e}", manifest_path.display()))?;
    let kernels = manifest["kernels"].as_array().ok_or("DeepEP manifest has no kernels")?;
    let cache = run_dir.join("deepep");
    std::fs::create_dir_all(cache.join("cache")).map_err(|e| io("the DeepEP cache", e))?;
    for row in kernels {
        let (Some(name), Some(shipped), Some(entry)) = (row["name"].as_str(), row["cache_key"].as_str(), row["entry"].as_str())
        else {
            return Err("DeepEP manifest kernel without name, cache_key or entry".into());
        };
        if name.contains(['/', '\t', '\n']) || entry.contains(['\t', '\n']) || shipped.contains('/') {
            return Err(format!("DeepEP manifest kernel {name} has an unusable name or entry"));
        }
        let source = layout.deepep_cache.join("cache").join(format!("kernel.{name}.{shipped}"));
        let code = std::fs::read(source.join("kernel.cu")).map_err(|e| io(&format!("DeepEP kernel {name}"), e))?;
        let key = deepep_key(name, &roots.deep_ep, &roots.nccl, &code);
        let dir = cache.join("cache").join(format!("kernel.{name}.{key}"));
        symlink(&source, &dir).map_err(|e| io(&format!("DeepEP kernel {name}"), e))?;
        for c in &cuda {
            table += &format!(
                "symbols\t{}/bin/cuobjdump -symbols {}/kernel.cubin 2>&1\tSTT_FUNC         STB_GLOBAL STO_ENTRY      {entry}\n",
                c.display(),
                dir.display()
            );
        }
    }
    let table_path = guard_dir.join("table.tsv");
    std::fs::write(&table_path, table).map_err(|e| io("the guard table", e))?;
    let mut staged = layout.clone();
    if let Some(r) = staged.roots.as_mut() {
        r.cuda = toolkit;
    }
    staged.preloads.insert(0, guard_path);
    staged.deepep_cache = cache;
    staged.guard_table = Some(table_path);
    Ok(staged)
}

/// The kernel groups of an installed build, under `<exe_dir>/inferground-kernels/hy4/`
/// (artifact class K: release assets the build fetches and checks against `kernels.toml`).
/// `stage-a`: the P3 stage A Triton kernels (`r5_native_stage_a`): the output gate's sigmoid-mul,
/// then the iHC.
pub const KERNEL_GROUPS: &[&str] = &[
    "dense", "norm", "head", "router", "moe", "prefill", "leaves", "fp8", "sdk", "projection", "rope",
    "deepgemm", "deepep", "deepgemm-runtime", "deepep-runtime", "stage-a",
];

/// The vision tower's kernel group under `<exe_dir>/inferground-kernels/hy4/` (P6): `libhy4_vit.so`,
/// its build record and `manifest.json`, compiled on the build host (hy4-serve
/// `native-build.toml`, build `vit`). Not one of [`KERNEL_GROUPS`]: only a launch with image
/// input on needs it ([`check_vision`]).
pub const VIT_GROUP: &str = "vit";

/// The hpc iHC kernel group under `<exe_dir>/inferground-kernels/hy4/`: `libhy4_ihc_hpc.so` (hpc-ops'
/// CUDA iHC behind its host shell) and its `manifest.json`, a release asset. Not one of
/// [`KERNEL_GROUPS`]: only a launch with `[scheduler] ihc_hpc` on (off by default) needs it
/// ([`launch_ihc`]).
pub const IHC_GROUP: &str = crate::r5_ihc_hpc::GROUP;

/// What to do when a launch with the hpc iHC on lacks its kernel group.
pub const IHC_FIX: &str = "fetch the ihc asset with ./build.sh, or set [scheduler] ihc_hpc = false";

/// What to do when a launch with image input on lacks the vit kernel group or the checkpoint's
/// image path (such a launch refuses on every path, never falls back to text).
pub const VISION_FIX: &str = "build the vit group with ./build.sh (native build), or set [scheduler] vision = false";

/// The CuTe DSL runtime the norm kernels load, under `<exe_dir>/inferground-kernels/runtime/`.
const CUTE_DSL_RUNTIME: &str = "cutlass-dsl/nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so";

/// Wheels of the pinned runtime (`<exe_dir>/inferground-kernels/runtime/<dest>`) whose
/// libraries the CUDA 13 wheels install under `nvidia/cu13/lib`.
const CU13_WHEELS: &[&str] = &["cuda", "cublas", "cufft", "cufile", "curand", "cusparse", "nvrtc", "cupti", "nvjitlink"];

/// Host libraries the workers preload by name (the dynamic loader finds them): the CUDA
/// driver and the Python runtime the DeepGEMM provider links. Prerequisites of the host,
/// never shipped.
pub const HOST_PRELOADS: &[&str] = &["libcuda.so.1", "libpython3.12.so.1.0"];

/// The remedy an installed layout's refusal names: the build that fetches the kernel groups and
/// the pinned runtime (`./build.sh` requires the hardware profile).
const REBUILD: &str = "rebuild with ./build.sh --model hy4 --hw b200x8";

fn text<'a>(v: &'a Value, what: &str) -> Result<&'a str, String> {
    v.as_str().ok_or_else(|| format!("layout {what} must be text"))
}
fn absolute(v: &Value, what: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(text(v, what)?);
    if !path.is_absolute() || path.components().any(|c| c == std::path::Component::ParentDir) {
        return Err(format!("layout {what} must be an absolute path"));
    }
    Ok(path)
}
fn bundle(v: &Value, what: &str) -> Result<Bundle, String> {
    let digest = text(&v["manifest_sha256"], what)?;
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) {
        return Err(format!("layout {what} manifest_sha256 must be lowercase hexadecimal"));
    }
    Ok(Bundle { directory: absolute(&v["directory"], what)?, manifest_sha256: digest.to_owned() })
}
fn paths(v: &Value, what: &str) -> Result<Vec<PathBuf>, String> {
    v.as_array()
        .ok_or_else(|| format!("layout {what} must be a list"))?
        .iter()
        .map(|p| absolute(p, what))
        .collect()
}

impl Layout {
    /// From the manifest of a measured stage (`derive_inferground_stage.py` output): the same
    /// artifacts, checkpoint, preloads and libraries the official runs used.
    pub fn from_stage_manifest(m: &Value) -> Result<Self, String> {
        let a = &m["artifacts"];
        let nn = &a["nn"];
        Ok(Self {
            checkpoint: absolute(&m["checkpoint"], "checkpoint")?,
            dense: bundle(&nn["dense"], "dense")?,
            norm: bundle(&nn["norm"], "norm")?,
            head: bundle(&nn["head"], "head")?,
            router: bundle(&nn["router"], "router")?,
            moe: bundle(&nn["moe"], "moe")?,
            prefill: bundle(&nn["prefill"], "prefill")?,
            stage_a: bundle(&nn["stage_a"], "stage_a")?,
            leaves: absolute(&a["leaves"], "leaves")?,
            fp8: absolute(&a["fp8"], "fp8")?,
            sdk: absolute(&a["sdk"], "sdk")?,
            rope: absolute(&a["rope"], "rope")?,
            projection: absolute(&a["projection"], "projection")?,
            deepgemm_cache: absolute(&m["deepgemm"]["path"], "deepgemm")?,
            deepep_cache: absolute(&m["deepep"]["path"], "deepep")?,
            preloads: m["preloads"]
                .as_array()
                .ok_or("layout preloads must be a list")?
                .iter()
                .map(|row| absolute(&row["path"], "preload"))
                .collect::<Result<_, _>>()?,
            library_directories: paths(&m["library_directories"], "library directory")?,
            nccl_library: absolute(&m["nccl_library"], "nccl_library")?,
            roots: None,
            guard_table: None,
            vit: match &a["vit"] {
                Value::Null => None,
                v => Some(absolute(v, "vit")?),
            },
            ihc: match &a["ihc"] {
                Value::Null => None,
                v => Some(absolute(v, "ihc")?),
            },
        })
    }

    /// The layout of an installed build: every path under `kernels` (the
    /// `inferground-kernels` directory next to the binary) and the checkpoint. The official
    /// stage's preloads and library directories, in its order, with each venv or toolkit
    /// library replaced by the byte-identical one of the pinned runtime (checked by sha256).
    /// The guard, the toolkit placeholder and the DeepEP cache keys of this install are added
    /// per run by [`stage_installed`].
    pub fn from_installed(kernels: &Path, checkpoint: &Path) -> Result<Self, String> {
        for (what, p) in [("kernels directory", kernels), ("checkpoint", checkpoint)] {
            if !p.is_absolute() || p.components().any(|c| c == std::path::Component::ParentDir) {
                return Err(format!("layout {what} must be an absolute path"));
            }
        }
        let g = kernels.join("hy4");
        let runtime = kernels.join("runtime");
        let group = |name: &str| -> Result<PathBuf, String> {
            let dir = g.join(name);
            if !dir.is_dir() {
                return Err(format!("Hy4 kernel group {name} is not installed ({}); {REBUILD}", dir.display()));
            }
            Ok(dir)
        };
        let bundle = |name: &str| -> Result<Bundle, String> {
            let directory = group(name)?;
            let path = directory.join("manifest.json");
            let bytes = std::fs::read(&path).map_err(|e| format!("Hy4 kernel group {name}: {}: {e}", path.display()))?;
            Ok(Bundle { directory, manifest_sha256: crate::mtp_head::sha256_hex(&bytes) })
        };
        let file = |path: PathBuf| -> Result<PathBuf, String> {
            if !path.is_file() {
                return Err(format!("Hy4 runtime file is not installed: {}; {REBUILD}", path.display()));
            }
            Ok(path)
        };
        let directory = |path: PathBuf| -> Result<PathBuf, String> {
            if !path.is_dir() {
                return Err(format!("Hy4 runtime directory is not installed: {}; {REBUILD}", path.display()));
            }
            Ok(path)
        };
        let torch = runtime.join("torch/torch/lib");
        let tvm_ffi = runtime.join("tvm-ffi/tvm_ffi/lib");
        let nccl = runtime.join("nccl/nvidia/nccl");
        let nccl_library = file(nccl.join("lib/libnccl.so.2"))?;
        let deepgemm_runtime = group("deepgemm-runtime")?;
        // What the sdk and norm release assets leave to the wheels: the FMHA cubins and the
        // CuTe DSL runtime (byte-identical to the wheels'; the engine loads them from these paths).
        group("flashinfer-cubin")?;
        file(runtime.join(CUTE_DSL_RUNTIME))?;
        // The compiler-refusal guard goes first; [`stage_installed`] puts it in front.
        let mut preloads = vec![PathBuf::from(HOST_PRELOADS[0])];
        preloads.push(file(runtime.join("cuda/nvidia/cu13/lib/libcudart.so.13"))?);
        preloads.push(nccl_library.clone());
        for lib in ["libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so", "libtorch.so"] {
            preloads.push(file(torch.join(lib))?);
        }
        preloads.push(file(tvm_ffi.join("libtvm_ffi.so"))?);
        preloads.push(PathBuf::from(HOST_PRELOADS[1]));
        preloads.push(file(deepgemm_runtime.join("_C.so"))?);
        let mut library_directories = vec![directory(torch)?, directory(tvm_ffi)?, directory(nccl.join("lib"))?];
        for wheel in CU13_WHEELS {
            library_directories.push(directory(runtime.join(wheel).join("nvidia/cu13/lib"))?);
        }
        for lib in ["cudnn/nvidia/cudnn/lib", "cusparselt/nvidia/cusparselt/lib", "nvshmem/nvidia/nvshmem/lib"] {
            library_directories.push(directory(runtime.join(lib))?);
        }
        Ok(Self {
            checkpoint: checkpoint.to_path_buf(),
            dense: bundle("dense")?,
            norm: bundle("norm")?,
            head: bundle("head")?,
            router: bundle("router")?,
            moe: bundle("moe")?,
            prefill: bundle("prefill")?,
            stage_a: bundle("stage-a")?,
            leaves: group("leaves")?,
            fp8: group("fp8")?,
            sdk: group("sdk")?,
            rope: group("rope")?,
            projection: group("projection")?,
            deepgemm_cache: group("deepgemm")?,
            deepep_cache: group("deepep")?,
            preloads,
            library_directories,
            nccl_library,
            roots: Some(RuntimeRoots {
                deepgemm: deepgemm_runtime,
                deep_ep: group("deepep-runtime")?,
                nccl: directory(nccl)?,
                cuda: PathBuf::new(),
            }),
            guard_table: None,
            // Not checked here: a launch with image input off neither needs nor reads it.
            vit: Some(g.join(VIT_GROUP)),
            // Likewise: only a launch with the hpc iHC on needs it ([`launch_ihc`]).
            ihc: Some(g.join(IHC_GROUP)),
        })
    }

    fn artifacts(&self) -> Value {
        let b = |b: &Bundle| json!({"directory": b.directory, "manifest_sha256": b.manifest_sha256});
        json!({
            "nn": {"dense": b(&self.dense), "norm": b(&self.norm), "head": b(&self.head),
                   "router": b(&self.router), "moe": b(&self.moe), "prefill": b(&self.prefill),
                   "stage_a": b(&self.stage_a)},
            "leaves": self.leaves, "fp8": self.fp8, "sdk": self.sdk,
            "rope": self.rope, "projection": self.projection,
        })
    }
}

/// What a launch with image input on (`[scheduler] vision = true`, [`Defaults::vision`]) needs,
/// checked before any worker starts; each refusal names the part:
/// 1. the vision tower's kernel group ([`Layout::vit`]): installed, and passing the tower's own
///    check of it (`hy4_vit::engine::kernel_dir`: the library against its build record, the
///    record's device digest against the manifest's pin, the attention cubin by sha256). The
///    library is not opened here; each worker opens it;
/// 2. the checkpoint's image path: `config.json` and `processor_config.json`
///    (`hy4_image::checkpoint::vision_params`) and the 649 vision tower tensors in the index and
///    the shard headers (`hy4_image::checkpoint::check_vit_tensors`; no tensor data is read).
///
/// With image input off nothing of this is needed, and nothing here is called. Every path that
/// launches the workers calls this when image input is on (hy4-serve's `plan_launch` for the
/// installed build and for a stage manifest, `ig-hy4-serve --stage-manifest`): a missing or
/// failing part refuses the start with [`VISION_FIX`], never a text-only fallback.
pub fn check_vision(layout: &Layout) -> Result<(), String> {
    let dir = layout.vit.as_ref().ok_or_else(|| {
        format!(
            "Hy4 image input is on ([scheduler] vision = true), but the stage manifest names no {VIT_GROUP} kernel group (artifacts.vit): {VISION_FIX}"
        )
    })?;
    if !dir.is_dir() {
        return Err(format!(
            "Hy4 image input is on ([scheduler] vision = true), but the kernel group {VIT_GROUP} is not installed ({}): {VISION_FIX}",
            dir.display()
        ));
    }
    hy4_vit::engine::kernel_dir(dir)
        .map_err(|e| format!("Hy4 kernel group {VIT_GROUP} ({}): {e:#}; {VISION_FIX}", dir.display()))?;
    let checkpoint = &layout.checkpoint;
    let refused = |what: String| {
        format!("hy4 checkpoint {}: image input: {what}; image input needs the checkpoint's image files, or set [scheduler] vision = false", checkpoint.display())
    };
    let path = checkpoint.join("config.json");
    let bytes = std::fs::read(&path).map_err(|e| refused(format!("config.json: {e}")))?;
    let config: Value = serde_json::from_slice(&bytes).map_err(|e| refused(format!("config.json: {e}")))?;
    hy4_image::checkpoint::vision_params(checkpoint, &config).map_err(|e| refused(format!("{e:#}")))?;
    hy4_image::checkpoint::check_vit_tensors(checkpoint).map_err(|e| refused(format!("{e:#}")))?;
    Ok(())
}

/// The vision check of a launch (every path: hy4-serve's `plan_launch`, `ig-hy4-serve
/// --stage-manifest`): [`check_vision`] with image input on, nothing with it off.
pub fn launch_vision(defaults: &Defaults, layout: &Layout) -> Result<(), String> {
    if defaults.vision {
        check_vision(layout)
    } else {
        Ok(())
    }
}

/// The iHC check of a launch (every path: hy4-serve's `plan_launch`, `ig-hy4-serve
/// --stage-manifest`): with [`Defaults::ihc_hpc`] on, the layout names the ihc kernel group, and
/// for an installed build the group is there with its `manifest.json` (a measured stage's
/// directories are not read here, as for its other artifacts; each worker checks the manifest
/// and the library and opens it). A missing group refuses the start with [`IHC_FIX`]. Nothing
/// with it off.
pub fn launch_ihc(defaults: &Defaults, layout: &Layout) -> Result<(), String> {
    if !defaults.ihc_hpc {
        return Ok(());
    }
    let dir = layout.ihc.as_ref().ok_or_else(|| {
        format!(
            "Hy4 hpc iHC is on ([scheduler] ihc_hpc = true), but the stage manifest names no {IHC_GROUP} kernel group (artifacts.ihc): {IHC_FIX}"
        )
    })?;
    if layout.roots.is_some() && !dir.join("manifest.json").is_file() {
        return Err(format!(
            "Hy4 hpc iHC is on ([scheduler] ihc_hpc = true), but the kernel group {IHC_GROUP} is not installed ({}): {IHC_FIX}",
            dir.display()
        ));
    }
    Ok(())
}

/// One rank's worker configuration (`configurations` plus the `service` block of
/// `launch_spec`). The NCCL id comes from the front end (`HY4_NCCL_COOKIE`).
pub fn worker_config(
    layout: &Layout,
    defaults: &Defaults,
    rank: u8,
    session: &str,
    source_commit: &str,
    sync: &Path,
) -> Value {
    let mut service = Map::new();
    service.insert("sync".into(), json!(sync));
    service.insert("sync_timeout_ms".into(), json!(defaults.sync_timeout_ms));
    service.insert("policy".into(), json!(defaults.policy));
    if let Some(delay) = defaults.prefill_delay {
        service.insert("prefill_delay".into(), json!(delay));
    }
    if defaults.mixed_steps {
        service.insert("mixed_steps".into(), json!(true));
    }
    if defaults.lookup_drafts {
        service.insert("lookup_drafts".into(), json!(true));
    }
    if defaults.prefix_cache {
        service.insert("prefix_cache".into(), json!(true));
        let host = defaults.host_cache_bytes / RANKS as u64;
        if host > 0 {
            service.insert("host_cache_bytes".into(), json!(host));
            if let Some((source, available, reserve)) = &defaults.host_cache_origin {
                service.insert(
                    "host_cache_origin".into(),
                    json!({"source": source, "available": available, "reserve": reserve}),
                );
            }
            if let Some((dir, bytes)) = &defaults.disk_cache {
                service.insert("disk_cache_dir".into(), json!(dir));
                service.insert("disk_cache_bytes".into(), json!(bytes));
            }
        }
    }
    // Always written: the served default is on, and the worker must not fall back to its
    // absent-key reading (off) for a configuration this front end wrote.
    service.insert("batch_invariant".into(), json!(defaults.batch_invariant));
    if defaults.share_qkv_gate_quant {
        service.insert("share_qkv_gate_quant".into(), json!(true));
    }
    if defaults.static_sparse_decode {
        service.insert("static_sparse_decode".into(), json!(true));
    }
    if defaults.ihc_hpc {
        service.insert("ihc_hpc".into(), json!(layout.ihc));
    }
    // Image input: always written, as the switch says, so no worker reads an absent key; on, with
    // the vision tower's kernel group. Every launch path refuses image input on without the group
    // ([`check_vision`]) before it writes a configuration; a configuration that still had none
    // would be refused by the worker ("service vision is on without vision_kernels").
    service.insert("vision".into(), json!(defaults.vision));
    if let Some(dir) = layout.vit.as_ref().filter(|_| defaults.vision) {
        service.insert("vision_kernels".into(), json!(dir));
    }
    if defaults.hold_submissions > 0 {
        // The worker half of the same-plan gate: take submissions, step only after `release`.
        service.insert("hold".into(), json!(true));
    }
    let mut config = json!({
        "version": 1, "rank": rank, "session": session, "source_commit": source_commit,
        "checkpoint": layout.checkpoint, "artifacts": layout.artifacts(),
        "active_per_rank": defaults.active_per_rank, "chunk_rows": defaults.chunk_rows,
        "resident_tokens": defaults.resident_tokens, "score_bytes": defaults.score_bytes,
        // Without MTP or DFly2 the worker takes one (unused) draft count. DFly2 never sets `mtp`.
        "mtp": defaults.mtp_drafts > 0 && !defaults.dfly, "mtp_drafts": defaults.mtp_drafts.max(1),
        "verify_graph": defaults.verify_graph,
        "service": Value::Object(service),
    });
    // DFly2 on writes `dfly` and the service's `prefill_drafts` and `backlog_tokens`; off writes
    // none of them, so a configuration with it off is byte for byte the one before the switch.
    if defaults.dfly {
        config["dfly"] = json!(true);
        config["service"]["prefill_drafts"] = json!(defaults.prefill_drafts);
        config["service"]["backlog_tokens"] = json!(defaults.backlog_tokens);
    }
    // Other machine step rows than the default 8,192 write `step_rows` (the worker reserves the
    // overflow block for them); 8,192 writes no key.
    if defaults.step_rows as usize != crate::serve_scheduler::MACHINE_STEP_ROWS {
        config["step_rows"] = json!(defaults.step_rows);
    }
    // Pooled prefill on writes `pooled_prefill` (the worker adds the scratch region to every KV
    // allocation); off writes no key, so the configuration is byte for byte the one before it.
    if defaults.pooled_prefill {
        config["pooled_prefill"] = json!(true);
    }
    // The BF16 attention inputs on write `bf16_attention_inputs` (the worker serves the
    // attention-inputs revert table); off writes no key, so the configuration is byte for byte the
    // one before the switch.
    if defaults.bf16_attention_inputs {
        config["bf16_attention_inputs"] = json!(true);
    }
    config
}

/// Variables a worker inherits from the launching process; everything else is set here.
/// `TESTKIT_RUN_ID` only marks the process tree (testkit finds and reaps a run's processes
/// by it); no worker reads it.
const INHERITED: &[&str] = &["PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "TZ", "TESTKIT_RUN_ID"];

/// Comma-separated names of further variables every worker inherits unchanged (unset or
/// empty: none), for a deployment's own process-tree markers, e.g. the variable a job
/// runner finds and reaps its processes by. A name the launcher sets itself (`worker_env`)
/// keeps the launcher's value. The list is read under this name, the project's name after its
/// 2026-11-30 rename, and under [`INHERIT_ENV_BEFORE_RENAME`]; a worker inherits every name
/// either one lists.
pub const INHERIT_ENV: &str = "INFERGROUND_INHERIT_ENV";

/// [`INHERIT_ENV`] under the project's name before the rename, which job runners still set.
/// Written in two pieces: the whole-tree rename (scripts/ig/rename-ig.py) rewrites every
/// spelling of the old project name in the source, and a single literal would turn into
/// [`INHERIT_ENV`] itself.
pub const INHERIT_ENV_BEFORE_RENAME: &str = concat!("DEEP", "SPARK_INHERIT_ENV");

/// The names the two inherit lists ([`INHERIT_ENV`], [`INHERIT_ENV_BEFORE_RENAME`]) give in
/// `inherited`: their union, each name once, in the order of first appearance (blank entries
/// skipped).
fn listed_names(inherited: &[(String, String)]) -> Vec<&str> {
    let mut names = Vec::new();
    for name in inherited
        .iter()
        .filter(|(k, _)| k == INHERIT_ENV || k == INHERIT_ENV_BEFORE_RENAME)
        .flat_map(|(_, v)| v.split(','))
        .map(str::trim)
        .filter(|n| !n.is_empty())
    {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

/// The worker switch of Mega MoE ([`Defaults::mega_moe`]), read by `r5_native_moe`.
pub const MEGA_MOE_ENV: &str = "HY4_MEGA_MOE";

/// One rank's environment (`environment` of `capacity_runtime.py`): the fixed backend
/// switches, the frozen JIT caches and the preloads. `inherited` supplies `INHERITED`, the
/// names the inherit lists give and any `HY4_DEBUG_*` switch, which is passed through (and
/// reported by the worker). `CUDA_VISIBLE_DEVICES` is always all eight GPUs, whatever the
/// launching process sets, so a launch from a process that hides the GPUs is refused by
/// `serve_front::refuse_hidden_gpus` (incident 2026-11-28).
pub fn worker_env(layout: &Layout, rank: u8, inherited: &[(String, String)]) -> Vec<(String, String)> {
    let join = |paths: &[PathBuf]| paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(":");
    let listed = listed_names(inherited);
    let mut env: Vec<(String, String)> = inherited
        .iter()
        .filter(|(k, _)| INHERITED.contains(&k.as_str()) || listed.contains(&k.as_str()) || k.starts_with("HY4_DEBUG_"))
        .cloned()
        .collect();
    let fixed: [(&str, String); 18] = [
        ("LD_PRELOAD", join(&layout.preloads)),
        ("LD_LIBRARY_PATH", join(&layout.library_directories)),
        ("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7".into()),
        ("CUDA_DISABLE_PTX_JIT", "1".into()),
        ("CUDA_MODULE_LOADING", "EAGER".into()),
        ("DG_JIT_CACHE_DIR", layout.deepgemm_cache.display().to_string()),
        ("DG_JIT_USE_NVRTC", "0".into()),
        ("EP_JIT_CACHE_DIR", layout.deepep_cache.display().to_string()),
        ("EP_DISABLE_GIN", "1".into()),
        ("EP_REUSE_NCCL_COMM", "0".into()),
        ("OMP_NUM_THREADS", "1".into()),
        ("TVM_FFI_DISABLE_TORCH_C_DLPACK", "1".into()),
        ("HF_HUB_OFFLINE", "1".into()),
        ("TRANSFORMERS_OFFLINE", "1".into()),
        ("HY4_R5_NATIVE_PREFILL_MOE_DIR", layout.prefill.directory.display().to_string()),
        ("HY4_R6_BF16_MLP_INPUT", "1".into()),
        ("HY4_CAPACITY_RANK", rank.to_string()),
        ("RUST_BACKTRACE", "1".into()),
    ];
    let roots = layout.roots.as_ref().map(RuntimeRoots::env).into_iter().flatten();
    let table = layout.guard_table.iter().map(|t| ("HY4_GUARD_TABLE", t.display().to_string()));
    for (k, v) in fixed.into_iter().chain(roots).chain(table) {
        env.retain(|(name, _)| name != k);
        env.push((k.to_owned(), v));
    }
    env
}

/// What the launcher writes before starting the workers.
pub struct Prepared {
    pub spec: Spec,
    /// (path, contents) of every rank's configuration file.
    pub configs: Vec<(PathBuf, Vec<u8>)>,
}

/// The front end's launch spec for a service run in `run_dir`: every rank runs
/// `exe worker --config <run_dir>/configs/rank-R.json --out <run_dir>/workers`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_launch(
    layout: &Layout,
    defaults: &Defaults,
    exe: &Path,
    worker_args: &[&str],
    run_dir: &Path,
    sync: &Path,
    session: &str,
    source_commit: &str,
    inherited: &[(String, String)],
) -> Prepared {
    let mut workers = Vec::with_capacity(RANKS);
    let mut configs = Vec::with_capacity(RANKS);
    for rank in 0..RANKS as u8 {
        let path = run_dir.join("configs").join(format!("rank-{rank}.json"));
        let config = worker_config(layout, defaults, rank, session, source_commit, sync);
        let mut bytes = serde_json::to_vec(&config).expect("configuration JSON");
        bytes.push(b'\n');
        configs.push((path.clone(), bytes));
        let mut command = vec![exe.display().to_string()];
        command.extend(worker_args.iter().map(|a| (*a).to_owned()));
        command.extend([
            "--config".to_owned(),
            path.display().to_string(),
            "--out".to_owned(),
            run_dir.join("workers").display().to_string(),
        ]);
        let mut env = worker_env(layout, rank, inherited);
        // The launch decides Mega MoE: an inherited value never reaches a worker.
        env.retain(|(name, _)| name != MEGA_MOE_ENV);
        if defaults.mega_moe {
            env.push((MEGA_MOE_ENV.to_owned(), "1".to_owned()));
        }
        workers.push(WorkerSpec { command, env, cwd: run_dir.to_owned() });
    }
    let spec = Spec {
        workers,
        sync: sync.to_owned(),
        control: run_dir.join("control"),
        port: 0,
        active_per_rank: defaults.active_per_rank as usize,
        resident_tokens: u64::from(defaults.resident_tokens),
        queue_capacity: defaults.queue_capacity,
        request_timeout: defaults.request_timeout,
        ready_timeout: defaults.ready_timeout,
        hold_submissions: defaults.hold_submissions,
        nccl_library: Some(layout.nccl_library.clone()),
        eos_token_ids: None,
        pooled_prefill: defaults.pooled_prefill,
    };
    Prepared { spec, configs }
}

/// The model's EOS ids: the union of `eos_token_id` in `generation_config.json` and
/// `config.json`, each an integer or a list.
pub fn eos_token_ids(checkpoint: &Path) -> Result<Vec<u32>, String> {
    let mut ids = Vec::new();
    for name in ["generation_config.json", "config.json"] {
        let path = checkpoint.join(name);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let v: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        ids.extend(eos_of(&v["eos_token_id"]).map_err(|e| format!("{}: {e}", path.display()))?);
    }
    ids.sort_unstable();
    ids.dedup();
    if ids.is_empty() {
        return Err("the checkpoint names no EOS token".into());
    }
    Ok(ids)
}
fn eos_of(v: &Value) -> Result<Vec<u32>, &'static str> {
    let id = |v: &Value| {
        v.as_u64()
            .filter(|&t| t < u64::from(crate::serve_wire::VOCAB))
            .map(|t| t as u32)
            .ok_or("eos_token_id outside the vocabulary")
    };
    match v {
        Value::Null => Ok(Vec::new()),
        Value::Array(ids) => ids.iter().map(id).collect(),
        other => Ok(vec![id(other)?]),
    }
}

/// A fresh 16-byte session id, lowercase hex.
pub fn new_session() -> Result<String, String> {
    use std::io::Read;
    let mut bytes = [0u8; 16];
    std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut bytes)).map_err(|e| e.to_string())?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

/// The commit this binary was built from (zeros when unknown).
pub const SOURCE_COMMIT: &str = env!("IG_GIT_SHA_FULL");

#[cfg(test)]
mod tests {
    use super::*;

    fn stage() -> Value {
        let b = |n: &str| json!({"directory": format!("/x/{n}"), "manifest_sha256": "ab".repeat(32)});
        json!({
            "checkpoint": "/w/GLM-5.3",
            "artifacts": {"nn": {"dense": b("dense"), "norm": b("norm"), "head": b("head"),
                "router": b("router"), "moe": b("moe"), "prefill": b("prefill"), "stage_a": b("stage-a")},
                "leaves": "/x/leaves", "fp8": "/x/fp8", "sdk": "/x/sdk", "rope": "/x/rope",
                "projection": "/x/projection"},
            "deepgemm": {"path": "/x/dg"}, "deepep": {"path": "/x/ep"},
            "preloads": [{"path": "/x/guard/no-compile.so"}, {"path": "/lib/libcuda.so.1"}],
            "library_directories": ["/l/a", "/l/b"],
            "nccl_library": "/l/a/libnccl.so.2",
        })
    }

    #[test]
    fn a_rank_configuration_is_the_official_stage_configuration() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let mut config = worker_config(&layout, &B200X8, 3, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        // The keys and values `configurations` + `launch_spec` write for the adopted stage.
        let official = json!({"version":1,"rank":3,"session":"0".repeat(32),"source_commit":"1".repeat(40),
            "checkpoint":"/w/GLM-5.3","artifacts":stage()["artifacts"],
            "active_per_rank":32,"chunk_rows":4096,"resident_tokens":1048576,"score_bytes":536870912,
            "mtp":true,"mtp_drafts":3,"verify_graph":true,
            "service":{"sync":"/dev/shm/s","sync_timeout_ms":120000,"policy":"prefill_first",
                "prefill_delay":30,"mixed_steps":true,"lookup_drafts":true}});
        // The intended differences: there is no prefill delay since 2026-11-22 (no key) where
        // the official stage ran 30, and the batch-invariant logits are on by default (hy4). The
        // prefix cache is off in the launch defaults, as the official stage measured it: no key.
        assert!(config["service"].get("prefix_cache").is_none());
        assert!(official["service"].get("prefix_cache").is_none());
        assert!(config["service"].get("prefill_delay").is_none());
        assert_eq!(config["service"]["batch_invariant"], json!(true));
        // And DFly2 in place of MTP (hy4): Hy4 has no MTP layer, so MTP stays off (mtp false, where
        // the official stage ran 3 drafts), the verify graphs need MTP drafts, and the
        // history-lookup drafts ride MTP verify steps (the scheduler refuses them without). Its
        // speculative decoding is DFly2, on by default: `dfly` with its K = 5 drafts.
        assert_eq!((config["mtp"].clone(), config["mtp_drafts"].clone()), (json!(false), json!(5)));
        assert_eq!(config["dfly"], json!(true));
        assert_eq!(config["verify_graph"], json!(false));
        assert!(config["service"].get("lookup_drafts").is_none());
        // Image input (P6) is a key the official stage predates: written as the switch says (on);
        // this measured stage names no vit kernel group, so no vision_kernels (every launch path
        // refuses such a start before it writes a configuration, `check_vision`).
        assert_eq!(config["service"]["vision"], json!(true));
        assert!(config["service"].get("vision_kernels").is_none());
        // The shared q_a / gate quantization, the single-launch sparse decode and the hpc iHC are
        // keys the official stage predates, on by default (2026-12-07); this measured stage names
        // no ihc kernel group, so null (every launch path refuses such a start, `launch_ihc`).
        assert_eq!(config["service"]["share_qkv_gate_quant"], json!(true));
        assert_eq!(config["service"]["static_sparse_decode"], json!(true));
        assert_eq!(config["service"]["ihc_hpc"], Value::Null);
        // The KV pool gives up what the revert table's BF16 banks and DFly2 take
        // (B200X8_DFLY_RESIDENT_TOKENS), where the official stage holds 1,048,576.
        assert_eq!(config["resident_tokens"], json!(B200X8_DFLY_RESIDENT_TOKENS));
        config["resident_tokens"] = json!(1_048_576);
        config.as_object_mut().unwrap().remove("dfly");
        // DFly2's rows per step (2,240), where the official stage ran 4,096, and its backlog-gated
        // depth (0 drafts above 4,096 queued prompt tokens).
        assert_eq!((config["chunk_rows"].clone(), config["service"]["prefill_drafts"].clone()), (json!(2240), json!(0)));
        assert_eq!(config["service"]["backlog_tokens"], json!(4096));
        config["chunk_rows"] = json!(4096);
        config["service"].as_object_mut().unwrap().remove("prefill_drafts");
        config["service"].as_object_mut().unwrap().remove("backlog_tokens");
        // DFly2's 17,920 machine step rows, with their overflow reserve, where the stage ran 8,192.
        assert_eq!(config["step_rows"], json!(17_920));
        config.as_object_mut().unwrap().remove("step_rows");
        // Everything else is the official stage configuration, key by key.
        config["service"].as_object_mut().unwrap().remove("prefix_cache");
        config["service"].as_object_mut().unwrap().remove("batch_invariant");
        config["service"].as_object_mut().unwrap().remove("vision");
        for key in ["share_qkv_gate_quant", "static_sparse_decode", "ihc_hpc"] {
            config["service"].as_object_mut().unwrap().remove(key);
        }
        config["service"]["prefill_delay"] = json!(30);
        config["mtp"] = json!(true);
        config["mtp_drafts"] = json!(3);
        config["verify_graph"] = json!(true);
        config["service"]["lookup_drafts"] = json!(true);
        assert_eq!(config, official);
    }

    #[test]
    fn the_batch_invariant_key_is_written_explicitly_on_and_off() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        const { assert!(B200X8.batch_invariant) };
        let on = worker_config(&layout, &B200X8, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        assert_eq!(on["service"]["batch_invariant"], json!(true));
        let mut d = B200X8.clone();
        d.batch_invariant = false;
        let off = worker_config(&layout, &d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        assert_eq!(off["service"]["batch_invariant"], json!(false));
    }

    /// A host tier size the user gave, fitted to the host's free memory: whole on an idle node,
    /// smaller where another job holds memory, off below 8 GiB; as given when the memory cannot
    /// be read. The cgroup limit counts like `auto`'s.
    #[test]
    fn a_given_host_tier_size_fits_the_free_memory() {
        const GIB: u64 = 1 << 30;
        const RESERVE: u64 = 64 * GIB;
        // The size measured for long conversations.
        const LONG: u64 = 1536 * GIB;
        let free = |gib: u64| Ok(HostMemory { mem_available: gib * GIB, cgroup_max: None, cgroup_current: None });
        // An idle 2 TiB node: the whole 1536 GiB, 192 GiB per rank.
        let idle = fit_host_tier(LONG, free(1_900), RESERVE);
        assert_eq!((idle.bytes, idle.available), (LONG, Some(1_900 * GIB)));
        assert_eq!(
            idle.note,
            "the host KV tier: 1536.0 GiB (192.0 GiB per rank; 1900.0 GiB free, less 64.0 GiB for the server and 64.0 GiB for the rest of the host)"
        );
        // Exactly the size and its margins: still whole; a smaller size is not grown.
        assert_eq!(fit_host_tier(LONG, free(1_664), RESERVE).bytes, LONG);
        assert_eq!(fit_host_tier(64 * GIB, free(1_900), RESERVE).bytes, 64 * GIB);
        // Another job holds memory: 620 GiB free leaves 492 GiB, 61.5 GiB per rank.
        let tight = fit_host_tier(LONG, free(620), RESERVE);
        assert_eq!(tight.bytes, 492 * GIB);
        assert_eq!(
            tight.note,
            "the host KV tier shrinks from 1536.0 GiB to 492.0 GiB (61.5 GiB per rank) to fit the host's memory (620.0 GiB free, less 64.0 GiB for the server and 64.0 GiB for the rest of the host)"
        );
        // A cgroup limit below MemAvailable bounds it the same way.
        let limited = HostMemory { mem_available: 1_900 * GIB, cgroup_max: Some(700 * GIB), cgroup_current: Some(80 * GIB) };
        assert_eq!(fit_host_tier(LONG, Ok(limited), RESERVE).bytes, 492 * GIB);
        // Under 8 GiB left: off, and the server starts without it.
        let off = fit_host_tier(LONG, free(135), RESERVE);
        assert_eq!((off.bytes, off.available), (0, Some(135 * GIB)));
        assert_eq!(
            off.note,
            "the host KV tier (1536.0 GiB) is off: 7.0 GiB would fit (135.0 GiB free, less 64.0 GiB for the server and 64.0 GiB for the rest of the host), below 8.0 GiB"
        );
        assert_eq!(fit_host_tier(LONG, free(100), RESERVE).bytes, 0);
        assert_eq!(fit_host_tier(LONG, free(136), RESERVE).bytes, 8 * GIB);
        // The free memory unreadable: as given (a pin that fails is still retried smaller).
        let unread = fit_host_tier(LONG, Err(std::io::Error::other("no /proc")), RESERVE);
        assert_eq!((unread.bytes, unread.available), (LONG, None));
        assert!(unread.note.ends_with("as given; the host's free memory cannot be read: no /proc"), "{}", unread.note);
        // A fitted size a rank cannot pin is retried at half and a quarter (capacity_service's
        // `a_failed_pin_is_retried_smaller_then_turned_off` runs the retries).
        let per_rank = idle.bytes / RANKS as u64;
        assert_eq!(inferground_cache::host_size::pin_attempts(per_rank, 0), vec![192 * GIB, 96 * GIB, 48 * GIB]);
    }

    #[test]
    fn the_prefix_cache_key_appears_only_when_it_is_on() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        // Off in the launch defaults (hy4-serve's built-in default configuration turns it on).
        const { assert!(!B200X8.prefix_cache) };
        let off = worker_config(&layout, &B200X8, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        assert!(off["service"].get("prefix_cache").is_none());
        let mut d = B200X8.clone();
        d.prefix_cache = true;
        let on = worker_config(&layout, &d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        assert_eq!(on["service"]["prefix_cache"], json!(true));
    }

    /// A directory of the P6 launch tests under the temporary directory: fixed names, files
    /// rewritten on every run, nothing removed.
    fn vision_scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("hy4-launch-vision").join(name);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Stand-in bytes of the vit group's library and cubin, and the device digest its record and
    /// manifest pin.
    const VIT_LIBRARY: &[u8] = b"stand-in of libhy4_vit.so";
    const VIT_CUBIN: &[u8] = b"stand-in of the StaticContext cubin";
    const VIT_CUBIN_KEY: &str = "fmha/trtllm-gen/fmhaSm100aKernel_QkvBfloat16OBfloat16H128PackedQkvDenseVarSeqQ256Kv128StaticContext.cubin";

    /// A vit kernel group in `dir` as the native build writes it, passing
    /// `hy4_vit::engine::kernel_dir` (stand-in library and cubin bytes; nothing is opened).
    fn vit_group(dir: &Path) -> PathBuf {
        let sha = crate::mtp_head::sha256_hex;
        let digest = "cd".repeat(32);
        std::fs::create_dir_all(dir.join("cubins")).unwrap();
        std::fs::write(dir.join("libhy4_vit.so"), VIT_LIBRARY).unwrap();
        let record = json!({"bytes": VIT_LIBRARY.len(), "sha256": sha(VIT_LIBRARY), "device_digest": digest});
        std::fs::write(dir.join("libhy4_vit.so.json"), serde_json::to_vec(&record).unwrap()).unwrap();
        let name = VIT_CUBIN_KEY.rsplit('/').next().unwrap();
        std::fs::write(dir.join("cubins").join(name), VIT_CUBIN).unwrap();
        let manifest = json!({
            "modules": {"libhy4_vit.so": {"built": "host", "device_digest": digest}},
            "cubins": [{"key": VIT_CUBIN_KEY, "bytes": VIT_CUBIN.len(), "sha256": sha(VIT_CUBIN)}],
        });
        std::fs::write(dir.join("manifest.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        dir.to_path_buf()
    }

    /// A checkpoint view with the image path in `dir`: hy4-image's minimal `config.json` and
    /// `processor_config.json`, and a tensor index whose header-only shards hold the 649 vision
    /// tower tensors (no tensor data).
    fn vision_checkpoint(dir: &Path) -> PathBuf {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../hy4-image/tests/fixtures/checkpoint-min");
        std::fs::create_dir_all(dir).unwrap();
        for name in ["config.json", "processor_config.json"] {
            std::fs::write(dir.join(name), std::fs::read(fixture.join(name)).unwrap()).unwrap();
        }
        let mut map = Map::new();
        let mut header = json!({"__metadata__": {"format": "pt"}});
        for (name, shape) in hy4_image::checkpoint::vit_tensors() {
            map.insert(name.clone(), json!("model-00001-of-00001.safetensors"));
            header[name] = json!({"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]});
        }
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&json!({"weight_map": map})).unwrap()).unwrap();
        let header = serde_json::to_vec(&header).unwrap();
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(&header);
        std::fs::write(dir.join("model-00001-of-00001.safetensors"), shard).unwrap();
        dir.to_path_buf()
    }

    /// The test stage with its checkpoint and, if given, its vit kernel group.
    fn vision_layout(checkpoint: &Path, vit: Option<&Path>) -> Layout {
        let mut m = stage();
        m["checkpoint"] = json!(checkpoint);
        if let Some(vit) = vit {
            m["artifacts"]["vit"] = json!(vit);
        }
        Layout::from_stage_manifest(&m).unwrap()
    }

    /// P6: every rank configuration says whether it opens the vision tower, on or off, and names
    /// the vit kernel group when on; a layout without the group runs text only.
    #[test]
    fn the_vision_key_is_written_on_and_off_and_on_names_the_vit_group() {
        const { assert!(B200X8.vision) };
        let mut m = stage();
        m["artifacts"]["vit"] = json!("/x/vit");
        let with_vit = Layout::from_stage_manifest(&m).unwrap();
        assert_eq!(with_vit.vit, Some(PathBuf::from("/x/vit")));
        let config = |layout: &Layout, d: &Defaults| worker_config(layout, d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        let on = config(&with_vit, &B200X8);
        assert_eq!((on["service"]["vision"].clone(), on["service"]["vision_kernels"].clone()), (json!(true), json!("/x/vit")));
        // The group is named in the service block only, never among the bundles.
        assert_eq!(on["artifacts"], stage()["artifacts"]);
        let mut d = B200X8.clone();
        d.vision = false;
        let off = config(&with_vit, &d);
        assert_eq!(off["service"]["vision"], json!(false));
        assert!(off["service"].get("vision_kernels").is_none());
        // A stage without the group under the vision-on default: no text-only fallback
        // (refused, never text only). Every launch path refuses it before it writes a configuration
        // (check_vision); a configuration written anyway says vision on without a group, which
        // the worker refuses.
        let without = Layout::from_stage_manifest(&stage()).unwrap();
        assert!(check_vision(&without).unwrap_err().ends_with(VISION_FIX));
        let written = config(&without, &B200X8);
        assert_eq!(written["service"]["vision"], json!(true));
        assert!(written["service"].get("vision_kernels").is_none());
        // Every rank configuration of a launch carries it.
        for (defaults, want) in [(&B200X8, json!(true)), (&d, json!(false))] {
            let p = prepare_launch(
                &with_vit, defaults, Path::new("/opt/inferground"), &["worker"], Path::new("/run/s"),
                Path::new("/dev/shm/s"), &"0".repeat(32), &"1".repeat(40), &[],
            );
            for (path, bytes) in &p.configs {
                let config: Value = serde_json::from_slice(bytes).unwrap();
                assert_eq!(config["service"]["vision"], want, "{}", path.display());
            }
        }
    }

    /// With the hpc iHC on (`ihc_hpc = true`), a launch without its kernel group refuses on every path,
    /// naming the missing part and the fix: a stage manifest that names no `artifacts.ihc`, an
    /// installed build without `hy4/ihc/manifest.json`. With the group, or with the switch off,
    /// the launch goes on.
    #[test]
    fn every_launch_path_refuses_the_hpc_ihc_without_its_group() {
        const { assert!(!B200X8.ihc_hpc) };
        let off = B200X8.clone();
        let mut on = B200X8.clone();
        on.ihc_hpc = true;
        let stage_without = Layout::from_stage_manifest(&stage()).unwrap();
        let e = launch_ihc(&on, &stage_without).unwrap_err();
        assert!(e.contains("artifacts.ihc") && e.ends_with(IHC_FIX), "{e}");
        launch_ihc(&off, &stage_without).unwrap();
        let mut m = stage();
        m["artifacts"]["ihc"] = json!("/x/ihc");
        launch_ihc(&on, &Layout::from_stage_manifest(&m).unwrap()).unwrap();
        let root = scratch("ihc-paths");
        let (kernels, _) = installed(&root);
        let installed_layout = Layout::from_installed(&kernels, Path::new("/w/Hy4-FP8")).unwrap();
        let e = launch_ihc(&on, &installed_layout).unwrap_err();
        assert!(e.contains("is not installed") && e.ends_with(IHC_FIX), "{e}");
        launch_ihc(&off, &installed_layout).unwrap();
        let group = kernels.join("hy4").join(IHC_GROUP);
        std::fs::create_dir_all(&group).unwrap();
        std::fs::write(group.join("manifest.json"), b"{}").unwrap();
        launch_ihc(&on, &installed_layout).unwrap();
    }

    /// With image input on, a launch without the vit kernel group refuses on
    /// every path, naming the missing key and the fix; with it off, the same launch starts text
    /// only and every rank is told so. The stage manifest path (hy4-serve's `hy4.stage_manifest`
    /// and `ig-hy4-serve --stage-manifest`, both through [`launch_vision`]) and the installed
    /// layout without `hy4/vit`.
    #[test]
    fn every_launch_path_refuses_vision_without_the_vit_group_and_starts_text_only_with_it_off() {
        let stage_layout = Layout::from_stage_manifest(&stage()).unwrap();
        let installed_layout = {
            let root = scratch("vision-paths");
            let (kernels, _) = installed(&root);
            Layout::from_installed(&kernels, Path::new("/w/Hy4-FP8")).unwrap()
        };
        let mut off = B200X8.clone();
        off.vision = false;
        for (path, layout, key) in [("stage manifest", &stage_layout, "artifacts.vit"), ("installed", &installed_layout, "is not installed")] {
            let e = launch_vision(&B200X8, layout).unwrap_err();
            assert!(e.contains(key) && e.ends_with(VISION_FIX), "{path}: {e}");
            assert!(e.contains("[scheduler] vision = true"), "{path}: {e}");
            launch_vision(&off, layout).unwrap();
            let p = prepare_launch(
                layout, &off, Path::new("/opt/inferground"), &["worker"], Path::new("/run/s"),
                Path::new("/dev/shm/s"), &"0".repeat(32), &"1".repeat(40), &[],
            );
            for (file, bytes) in &p.configs {
                let config: Value = serde_json::from_slice(bytes).unwrap();
                assert_eq!(config["service"]["vision"], json!(false), "{path}: {}", file.display());
                assert!(config["service"].get("vision_kernels").is_none(), "{path}: {}", file.display());
            }
        }
        assert_eq!(VISION_FIX, "build the vit group with ./build.sh (native build), or set [scheduler] vision = false");
    }

    #[test]
    fn a_stage_manifest_s_vit_group_is_optional_and_an_absolute_path() {
        assert_eq!(Layout::from_stage_manifest(&stage()).unwrap().vit, None);
        assert_eq!(Layout::from_stage_manifest(&stage()).unwrap().ihc, None);
        let mut with_ihc = stage();
        with_ihc["artifacts"]["ihc"] = json!("/x/ihc");
        assert_eq!(Layout::from_stage_manifest(&with_ihc).unwrap().ihc, Some(PathBuf::from("/x/ihc")));
        with_ihc["artifacts"]["ihc"] = json!("x/ihc");
        assert!(Layout::from_stage_manifest(&with_ihc).is_err(), "a relative ihc directory is refused");
        for bad in [json!("x/vit"), json!("/x/../vit"), json!(3)] {
            let mut m = stage();
            m["artifacts"]["vit"] = bad.clone();
            assert!(Layout::from_stage_manifest(&m).is_err(), "{bad}");
        }
    }

    /// P6 startup with image input on: each missing or wrong part is refused by name before any
    /// worker starts; the library is never opened.
    #[test]
    fn image_input_needs_the_vit_group_and_the_checkpoint_s_image_path() {
        let checkpoint = vision_checkpoint(&vision_scratch("checkpoint"));
        let vit = vit_group(&vision_scratch("vit"));
        assert_eq!(check_vision(&vision_layout(&checkpoint, Some(&vit))), Ok(()));
        // No group in the stage manifest.
        let e = check_vision(&vision_layout(&checkpoint, None)).unwrap_err();
        assert!(e.contains("names no vit kernel group (artifacts.vit)") && e.ends_with(VISION_FIX), "{e}");
        assert!(VISION_FIX.contains("./build.sh (native build)") && VISION_FIX.contains("[scheduler] vision = false"));
        // A group that is not there.
        let missing = vision_scratch("absent").join("vit");
        let e = check_vision(&vision_layout(&checkpoint, Some(&missing))).unwrap_err();
        assert_eq!(
            e,
            format!(
                "Hy4 image input is on ([scheduler] vision = true), but the kernel group vit is not installed ({}): {VISION_FIX}",
                missing.display()
            )
        );
        // A group the tower's own check refuses: no manifest, a library its record does not
        // describe, a device digest that is not the pinned one, a cubin of other bytes.
        let refused = |name: &str, spoil: &dyn Fn(&Path)| {
            let dir = vit_group(&vision_scratch(name));
            spoil(&dir);
            let e = check_vision(&vision_layout(&checkpoint, Some(&dir))).unwrap_err();
            assert!(e.starts_with(&format!("Hy4 kernel group vit ({}): ", dir.display())) && e.ends_with(VISION_FIX), "{e}");
            e
        };
        let e = refused("no-manifest", &|d| std::fs::write(d.join("manifest.json"), b"not json").unwrap());
        assert!(e.contains("manifest.json is not valid JSON"), "{e}");
        let e = refused("other-library", &|d| std::fs::write(d.join("libhy4_vit.so"), b"other bytes").unwrap());
        assert!(e.contains("is not the library its record libhy4_vit.so.json describes"), "{e}");
        let e = refused("other-digest", &|d| {
            let record = json!({"bytes": VIT_LIBRARY.len(), "sha256": crate::mtp_head::sha256_hex(VIT_LIBRARY), "device_digest": "ef".repeat(32)});
            std::fs::write(d.join("libhy4_vit.so.json"), serde_json::to_vec(&record).unwrap()).unwrap();
        });
        assert!(e.contains("is not the pinned build"), "{e}");
        let e = refused("other-cubin", &|d| {
            std::fs::write(d.join("cubins").join(VIT_CUBIN_KEY.rsplit('/').next().unwrap()), b"x").unwrap()
        });
        assert!(e.contains("does not match manifest.json"), "{e}");
        // A checkpoint without the image path: the text fixture of hy4-serve has no vision_config
        // and no processor_config.json; a checkpoint that lacks a vision tower tensor.
        let text = vision_scratch("text-checkpoint");
        std::fs::write(text.join("config.json"), br#"{"architectures":["HYV4VLForConditionalGeneration"]}"#).unwrap();
        let e = check_vision(&vision_layout(&text, Some(&vit))).unwrap_err();
        assert!(e.starts_with(&format!("hy4 checkpoint {}: image input: ", text.display())), "{e}");
        assert!(e.contains("processor_config.json"), "{e}");
        let short = vision_checkpoint(&vision_scratch("checkpoint-without-newline"));
        let index_path = short.join("model.safetensors.index.json");
        let mut index: Value = serde_json::from_slice(&std::fs::read(&index_path).unwrap()).unwrap();
        index["weight_map"].as_object_mut().unwrap().remove("vit.perceive.image_newline");
        std::fs::write(&index_path, serde_json::to_vec(&index).unwrap()).unwrap();
        let e = check_vision(&vision_layout(&short, Some(&vit))).unwrap_err();
        assert!(e.contains("vision tower tensor vit.perceive.image_newline missing"), "{e}");
        for e in [e, check_vision(&vision_layout(&checkpoint, None)).unwrap_err()] {
            assert!(!e.to_ascii_lowercase().contains("glm"), "{e}");
        }
    }

    #[test]
    fn without_drafts_a_rank_runs_without_mtp() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let mut d = B200X8.clone();
        d.mtp_drafts = 0;
        d.lookup_drafts = false;
        d.verify_graph = false;
        let config = worker_config(&layout, &d, 0, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        assert_eq!((config["mtp"].clone(), config["mtp_drafts"].clone()), (json!(false), json!(1)));
        assert!(config["service"].get("lookup_drafts").is_none());
        assert_eq!(config["verify_graph"], json!(false));
    }

    #[test]
    fn worker_environments_are_fixed_and_pass_only_named_variables() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let inherited = vec![
            ("PATH".to_owned(), "/bin".to_owned()),
            ("SECRET".to_owned(), "x".to_owned()),
            ("HY4_DEBUG_FIRST_CHUNK".to_owned(), "1024".to_owned()),
            ("CUDA_VISIBLE_DEVICES".to_owned(), "3".to_owned()),
            ("TESTKIT_RUN_ID".to_owned(), "0902c65196f5478ba327bcae5fc3ae0f".to_owned()),
            ("RUNNER_JOB".to_owned(), "job-1234".to_owned()),
        ];
        let env = worker_env(&layout, 5, &inherited);
        let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("SECRET"), None);
        assert_eq!(get("PATH"), Some("/bin"));
        assert_eq!(get("HY4_DEBUG_FIRST_CHUNK"), Some("1024"));
        // testkit's process-tree marker reaches every worker, so testkit can reap it; a
        // deployment's own marker only when an inherit list names it.
        assert_eq!(get("TESTKIT_RUN_ID"), Some("0902c65196f5478ba327bcae5fc3ae0f"));
        assert_eq!(get("RUNNER_JOB"), None);
        assert_eq!(get("CUDA_VISIBLE_DEVICES"), Some("0,1,2,3,4,5,6,7"));
        assert_eq!(get("LD_PRELOAD"), Some("/x/guard/no-compile.so:/lib/libcuda.so.1"));
        assert_eq!(get("HY4_R5_NATIVE_PREFILL_MOE_DIR"), Some("/x/prefill"));
        assert_eq!(get("HY4_CAPACITY_RANK"), Some("5"));
        assert_eq!(env.iter().filter(|(n, _)| n == "CUDA_VISIBLE_DEVICES").count(), 1);
    }

    #[test]
    fn the_layer_dump_takes_the_pool_the_formula_gives_without_the_combine_source() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let dump = vec![
            (LAYER_DUMP_ENV.to_owned(), "/x/dump".to_owned()),
            ("HY4_CAPACITY_LAYER_DUMP_LAYERS".to_owned(), "all".to_owned()),
            ("HY4_CAPACITY_LAYER_DUMP_EPOCHS".to_owned(), "1".to_owned()),
        ];
        assert!(!layer_dump_reaches_workers(&layout, &dump), "set but not inherited");
        for key in [INHERIT_ENV, INHERIT_ENV_BEFORE_RENAME] {
            let mut listed = dump.clone();
            listed.push((key.to_owned(), format!("{LAYER_DUMP_ENV},HY4_CAPACITY_LAYER_DUMP_LAYERS")));
            assert!(layer_dump_reaches_workers(&layout, &listed), "{key}");
        }
        let named_only = vec![(INHERIT_ENV.to_owned(), LAYER_DUMP_ENV.to_owned())];
        assert!(!layer_dump_reaches_workers(&layout, &named_only), "named but not set");
        // DFly2 off: the dump's pool.
        let mut defaults = with_dfly(B200X8.clone(), false, None, None).unwrap();
        let line = yield_pool_to_layer_dump(&mut defaults);
        assert_eq!(defaults.resident_tokens, layer_dump_resident_tokens());
        let value: Value = serde_json::from_str(line.strip_prefix("HY4_LAYER_DUMP_POOL ").unwrap()).unwrap();
        assert_eq!(value["given_up"], json!(B200X8_RESIDENT_TOKENS - layer_dump_resident_tokens()));
        assert_eq!(value["combine_source_bytes"], json!(COMBINE_SOURCE_SAVING));
        // DFly2 on (the default): the dump's pool with DFly2's bytes, below DFly2's.
        let mut defaults = B200X8.clone();
        let line = yield_pool_to_layer_dump(&mut defaults);
        assert_eq!(defaults.resident_tokens, layer_dump_resident_tokens_with(true, 17_920));
        assert!(layer_dump_resident_tokens_with(true, 17_920) < B200X8_DFLY_RESIDENT_TOKENS);
        let value: Value = serde_json::from_str(line.strip_prefix("HY4_LAYER_DUMP_POOL ").unwrap()).unwrap();
        assert_eq!(value["given_up"], json!(B200X8_DFLY_RESIDENT_TOKENS - layer_dump_resident_tokens_with(true, 17_920)));
        // A smaller configured pool is kept.
        let mut small = B200X8.clone();
        small.resident_tokens = 4096;
        yield_pool_to_layer_dump(&mut small);
        assert_eq!(small.resident_tokens, 4096);
    }

    #[test]
    fn an_inherit_list_passes_the_variables_it_lists_and_nothing_else() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let base = vec![
            ("RUNNER_JOB".to_owned(), "job-1234".to_owned()),
            ("RUNNER_HOST".to_owned(), "h3".to_owned()),
            ("SECRET".to_owned(), "x".to_owned()),
            ("CUDA_VISIBLE_DEVICES".to_owned(), "3".to_owned()),
        ];
        let get = |env: &[(String, String)], k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        // Either name of the list, alone, behaves the same.
        for key in [INHERIT_ENV, INHERIT_ENV_BEFORE_RENAME] {
            let run = |list: Option<&str>| {
                let mut inherited = base.clone();
                if let Some(list) = list {
                    inherited.push((key.to_owned(), list.to_owned()));
                }
                worker_env(&layout, 0, &inherited)
            };
            // Unset or empty: no further variable.
            for list in [None, Some(""), Some(" , ")] {
                let env = run(list);
                assert_eq!(get(&env, "RUNNER_JOB"), None, "{key} {list:?}");
                assert_eq!(get(&env, "RUNNER_HOST"), None, "{key} {list:?}");
            }
            // Listed names pass unchanged (blanks around a name ignored); unlisted ones do not,
            // nor does either list itself.
            let env = run(Some("RUNNER_JOB, RUNNER_HOST,,ABSENT"));
            assert_eq!(get(&env, "RUNNER_JOB").as_deref(), Some("job-1234"), "{key}");
            assert_eq!(get(&env, "RUNNER_HOST").as_deref(), Some("h3"), "{key}");
            assert_eq!(get(&env, "SECRET"), None, "{key}");
            assert_eq!(get(&env, "ABSENT"), None, "{key}");
            assert_eq!(get(&env, INHERIT_ENV), None, "{key}");
            assert_eq!(get(&env, INHERIT_ENV_BEFORE_RENAME), None, "{key}");
            // A listed name the launcher sets keeps the launcher's value.
            let env = run(Some("CUDA_VISIBLE_DEVICES"));
            assert_eq!(get(&env, "CUDA_VISIBLE_DEVICES").as_deref(), Some("0,1,2,3,4,5,6,7"), "{key}");
            assert_eq!(env.iter().filter(|(n, _)| n == "CUDA_VISIBLE_DEVICES").count(), 1, "{key}");
        }
    }

    /// Job runners set the inherit list under the project's name before the 2026-11-30 rename,
    /// after it, or both: only the old name, only the new one, both (their union, each name
    /// once) and neither.
    #[test]
    fn the_inherit_list_is_read_under_both_names_and_their_union_is_passed() {
        // Two names before and after the rename: the old one is spelled in pieces, so the
        // rename does not turn it into the new one.
        assert_ne!(INHERIT_ENV, INHERIT_ENV_BEFORE_RENAME);
        assert!(INHERIT_ENV.ends_with("_INHERIT_ENV") && INHERIT_ENV_BEFORE_RENAME.ends_with("_INHERIT_ENV"));
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let base = [("RUNNER_JOB", "job-1234"), ("RUNNER_HOST", "h3"), ("RUNNER_ZONE", "z1"), ("SECRET", "x")];
        let run = |old: Option<&str>, new: Option<&str>| {
            let mut inherited: Vec<(String, String)> = base.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
            if let Some(list) = old {
                inherited.push((INHERIT_ENV_BEFORE_RENAME.to_owned(), list.to_owned()));
            }
            if let Some(list) = new {
                inherited.push((INHERIT_ENV.to_owned(), list.to_owned()));
            }
            let listed: Vec<String> = listed_names(&inherited).into_iter().map(str::to_owned).collect();
            (listed, worker_env(&layout, 0, &inherited))
        };
        // The deployment variables a worker got, sorted (a name passed twice would show twice).
        let passed = |env: &[(String, String)]| {
            let mut names: Vec<String> =
                env.iter().filter(|(k, _)| k.starts_with("RUNNER_") || k == "SECRET").map(|(k, _)| k.clone()).collect();
            names.sort();
            names
        };
        let get = |env: &[(String, String)], k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        let (listed, env) = run(Some("RUNNER_JOB"), None);
        assert_eq!(listed, ["RUNNER_JOB"]);
        assert_eq!(passed(&env), ["RUNNER_JOB"]);
        assert_eq!(get(&env, "RUNNER_JOB").as_deref(), Some("job-1234"));
        let (listed, env) = run(None, Some("RUNNER_HOST"));
        assert_eq!(listed, ["RUNNER_HOST"]);
        assert_eq!(passed(&env), ["RUNNER_HOST"]);
        assert_eq!(get(&env, "RUNNER_HOST").as_deref(), Some("h3"));
        // RUNNER_HOST is in both lists: listed once, passed once, value unchanged.
        let (listed, env) = run(Some("RUNNER_JOB,RUNNER_HOST"), Some("RUNNER_HOST, RUNNER_ZONE"));
        assert_eq!(listed, ["RUNNER_JOB", "RUNNER_HOST", "RUNNER_ZONE"]);
        assert_eq!(passed(&env), ["RUNNER_HOST", "RUNNER_JOB", "RUNNER_ZONE"]);
        assert_eq!(get(&env, "RUNNER_HOST").as_deref(), Some("h3"));
        assert!(env.iter().all(|(k, _)| k != INHERIT_ENV && k != INHERIT_ENV_BEFORE_RENAME));
        let (listed, env) = run(None, None);
        assert!(listed.is_empty());
        assert!(passed(&env).is_empty());
    }

    /// Stage F's batch-invariant-off arm: `--batch-invariant on|off` sets the switch,
    /// absent keeps the default (on), and every rank's configuration carries the value.
    #[test]
    fn the_batch_invariant_switch_reaches_every_rank_configuration() {
        assert_eq!(on_off("--batch-invariant", None, B200X8.batch_invariant), Ok(true));
        assert_eq!(on_off("--batch-invariant", Some("off"), true), Ok(false));
        assert_eq!(on_off("--batch-invariant", Some("on"), false), Ok(true));
        for bad in ["", "ON", "true", "0", "1", "no"] {
            assert_eq!(on_off("--batch-invariant", Some(bad), true), Err(format!("--batch-invariant takes on or off, not {bad}")));
        }
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        for (value, want) in [(None, true), (Some("off"), false), (Some("on"), true)] {
            let mut defaults = B200X8.clone();
            defaults.batch_invariant = on_off("--batch-invariant", value, defaults.batch_invariant).unwrap();
            let p = prepare_launch(
                &layout, &defaults, Path::new("/opt/inferground"), &["worker"], Path::new("/run/s"),
                Path::new("/dev/shm/s"), &"0".repeat(32), &"1".repeat(40), &[],
            );
            assert_eq!(p.configs.len(), 8);
            for (_, bytes) in &p.configs {
                let config: Value = serde_json::from_slice(bytes).unwrap();
                assert_eq!(config["service"]["batch_invariant"], json!(want), "{value:?}");
            }
        }
    }

    #[test]
    fn the_launch_spec_names_eight_embedded_workers() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let p = prepare_launch(
            &layout, &B200X8, Path::new("/opt/inferground"), &["worker"], Path::new("/run/s"),
            Path::new("/dev/shm/s"), &"0".repeat(32), &"1".repeat(40), &[],
        );
        assert_eq!(p.spec.workers.len(), 8);
        assert_eq!(
            p.spec.workers[7].command,
            ["/opt/inferground", "worker", "--config", "/run/s/configs/rank-7.json", "--out", "/run/s/workers"]
        );
        assert_eq!(
            (p.spec.active_per_rank, p.spec.resident_tokens, p.spec.queue_capacity),
            (32, u64::from(B200X8_DFLY_RESIDENT_TOKENS), 256)
        );
        assert_eq!(p.configs[2].0, PathBuf::from("/run/s/configs/rank-2.json"));
    }

    /// The front spec, every field (destructured in full, so a new field must be added here),
    /// the workers' environments in their order.
    fn spec_value(spec: &Spec) -> Value {
        let Spec {
            workers,
            sync,
            control,
            port,
            active_per_rank,
            resident_tokens,
            queue_capacity,
            request_timeout,
            ready_timeout,
            hold_submissions,
            nccl_library,
            eos_token_ids,
            pooled_prefill,
        } = spec;
        let workers: Vec<Value> =
            workers.iter().map(|WorkerSpec { command, env, cwd }| json!({"command": command, "env": env, "cwd": cwd})).collect();
        let nanos = |d: &Duration| u64::try_from(d.as_nanos()).unwrap();
        let mut value = json!({
            "workers": workers, "sync": sync, "control": control, "port": port,
            "active_per_rank": active_per_rank, "resident_tokens": resident_tokens, "queue_capacity": queue_capacity,
            "request_timeout_ns": nanos(request_timeout), "ready_timeout_ns": nanos(ready_timeout),
            "hold_submissions": hold_submissions, "nccl_library": nccl_library, "eos_token_ids": eos_token_ids,
        });
        // A key only when on: the pinned launch digests stay those of the code before it.
        if *pooled_prefill {
            value["pooled_prefill"] = json!(true);
        }
        value
    }

    /// Every byte a launch hands over: the front spec ([`spec_value`]), then each rank's
    /// configuration file, path and contents.
    fn launch_bytes(p: &Prepared) -> Vec<u8> {
        let mut bytes = serde_json::to_vec(&spec_value(&p.spec)).unwrap();
        for (path, config) in &p.configs {
            bytes.push(b'\n');
            bytes.extend_from_slice(path.display().to_string().as_bytes());
            bytes.push(b'\n');
            bytes.extend_from_slice(config);
        }
        bytes
    }

    /// The digest of [`launch_bytes`] for the test stage and B200X8 ([`held_launch`] without a
    /// hold), taken with the code before `--hold-submissions` existed (commit 558282315), in
    /// both key orders serde_json writes: sorted, as `ig-hy4-serve` is built (`-p hy4-engine`
    /// alone), and insertion order, which hy4-serve's dependencies switch on (`preserve_order`)
    /// in a build with that crate (`--workspace`). A deliberate change of the defaults, the
    /// layout or the spec moves them: check that the change is the intended one, then update both.
    fn launch_before_the_hold() -> &'static str {
        if json!({"b": 0, "a": 0}).as_object().and_then(|m| m.keys().next()).is_some_and(|k| k == "b") {
            "469f4cde52b3c28a799b0a42090951904dd0c0ae8aa49924946d4b09800b9592"
        } else {
            "4d74ff5c55fc0990492922286ebd136018570fbeaa992bed19123abae4070a48"
        }
    }

    /// `ig-hy4-serve --stage-manifest` (`launch_from_defaults`) with `--hold-submissions` given
    /// as `value` (`None`: absent), for the test stage.
    fn held_launch(value: Option<&str>) -> Prepared {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        // DFly2 off: the digests were taken before DFly2 was the default
        // (`the_dfly_key_is_written_only_when_on_and_the_worker_reads_it` pins what it adds).
        let mut defaults = with_dfly(B200X8.clone(), false, None, None).unwrap();
        // The prefix cache on: the digests were taken while it was on by default
        // (`the_prefix_cache_key_appears_only_when_it_is_on` pins what it adds).
        defaults.prefix_cache = true;
        // The shared gate quantization, the single-launch sparse decode and the hpc iHC off: the
        // digests were taken before they existed (`a_rank_configuration_is_the_official_stage_configuration`
        // and capacity_worker's switch tests pin what they add).
        defaults.share_qkv_gate_quant = false;
        defaults.static_sparse_decode = false;
        defaults.ihc_hpc = false;
        defaults.hold_submissions = hold_count(value, &defaults).unwrap();
        let inherited = [("PATH".to_owned(), "/bin".to_owned())];
        prepare_launch(
            &layout, &defaults, Path::new("/opt/inferground"), &["worker"], Path::new("/run/s"),
            Path::new("/dev/shm/s"), &"0".repeat(32), &"1".repeat(40), &inherited,
        )
    }

    /// [`launch_bytes`] with each rank configuration's `service.vision` taken out (P6 added it
    /// after the hold digests were taken), after checking it is the default's (on; the test stage
    /// names no vit kernel group, so no `vision_kernels`). The key is the service block's last,
    /// so taking it out restores the earlier bytes in either key order. The KV pool, smaller since
    /// the digests were taken by what the revert table's BF16 banks hold
    /// ([`B200X8_RESIDENT_TOKENS`]), is checked and put back to 1,048,576 in the front spec and in
    /// every configuration (a number in place: the key order is unchanged).
    fn launch_bytes_before_vision(p: &Prepared) -> Vec<u8> {
        assert_eq!(p.spec.resident_tokens, u64::from(B200X8_RESIDENT_TOKENS));
        let mut spec = p.spec.clone();
        spec.resident_tokens = 1_048_576;
        let mut earlier = Prepared { spec, configs: Vec::with_capacity(p.configs.len()) };
        for (path, bytes) in &p.configs {
            let mut config: Value = serde_json::from_slice(bytes).unwrap();
            assert_eq!(config["resident_tokens"], json!(B200X8_RESIDENT_TOKENS), "{}", path.display());
            config["resident_tokens"] = json!(1_048_576);
            let service = config["service"].as_object_mut().unwrap();
            assert_eq!(service.keys().next_back().map(String::as_str), Some("vision"), "{}", path.display());
            assert_eq!(service.remove("vision"), Some(json!(B200X8.vision)), "{}", path.display());
            assert!(!service.contains_key("vision_kernels"), "{}", path.display());
            let mut bytes = serde_json::to_vec(&config).unwrap();
            bytes.push(b'\n');
            earlier.configs.push((path.clone(), bytes));
        }
        launch_bytes(&earlier)
    }

    /// P3 stage E, lease E1: the default (absent, or 0) leaves every byte of the launch as it
    /// was before the option: the front spec and every rank's configuration (with the
    /// always-written image input key, which came later, taken out after its check).
    #[test]
    fn without_a_hold_the_launch_is_byte_for_byte_the_one_before_the_option() {
        const { assert!(B200X8.hold_submissions == 0) };
        for value in [None, Some("0")] {
            let p = held_launch(value);
            assert_eq!(crate::mtp_head::sha256_hex(&launch_bytes_before_vision(&p)), launch_before_the_hold(), "{value:?}");
            assert_eq!(p.spec.hold_submissions, 0);
            for (_, bytes) in &p.configs {
                let config: Value = serde_json::from_slice(bytes).unwrap();
                assert!(config["service"].get("hold").is_none(), "{value:?}");
            }
        }
    }

    /// `--hold-submissions 8` (E1: one request pinned to each rank): the front end counts 8 and
    /// every rank's configuration holds; nothing else of the launch changes.
    #[test]
    fn a_hold_changes_only_the_front_count_and_every_rank_s_hold() {
        let (open, held) = (held_launch(None), held_launch(Some("8")));
        assert_eq!((open.spec.hold_submissions, held.spec.hold_submissions), (0, 8));
        let mut spec = spec_value(&held.spec);
        spec["hold_submissions"] = json!(0);
        assert_eq!(spec, spec_value(&open.spec));
        assert_eq!(held.configs.len(), RANKS);
        for ((open_path, open_bytes), (held_path, held_bytes)) in open.configs.iter().zip(&held.configs) {
            assert_eq!(held_path, open_path);
            let mut config: Value = serde_json::from_slice(held_bytes).unwrap();
            assert_eq!(config["service"]["hold"], json!(true), "{}", held_path.display());
            config["service"].as_object_mut().unwrap().remove("hold");
            let mut bytes = serde_json::to_vec(&config).unwrap();
            bytes.push(b'\n');
            assert_eq!(&bytes, open_bytes, "{}", held_path.display());
        }
    }

    #[test]
    fn the_hold_count_is_digits_within_what_the_front_end_admits() {
        let capacity = 32 * RANKS + 256;
        for (value, want) in [(None, 0), (Some("0"), 0), (Some("8"), 8), (Some("0008"), 8)] {
            assert_eq!(hold_count(value, &B200X8), Ok(want), "{value:?}");
        }
        assert_eq!(hold_count(Some(&capacity.to_string()), &B200X8), Ok(capacity));
        assert_eq!(
            hold_count(Some(&(capacity + 1).to_string()), &B200X8),
            Err(format!(
                "--hold-submissions {} exceeds the {capacity} requests the front end admits at once; the gate would never open",
                capacity + 1
            ))
        );
        for bad in ["", "+8", "-1", " 8", "8 ", "8.0", "eight", "99999999999999999999999"] {
            assert_eq!(
                hold_count(Some(bad), &B200X8),
                Err(format!("--hold-submissions takes a count of requests, not {bad}")),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn relative_or_parent_paths_are_refused() {
        let mut m = stage();
        m["checkpoint"] = json!("w/GLM-5.3");
        assert!(Layout::from_stage_manifest(&m).is_err());
        let mut m = stage();
        m["artifacts"]["fp8"] = json!("/x/../y");
        assert!(Layout::from_stage_manifest(&m).is_err());
        let mut m = stage();
        m["artifacts"]["nn"]["moe"]["manifest_sha256"] = json!("AB".repeat(32));
        assert!(Layout::from_stage_manifest(&m).is_err());
    }

    /// A minimal installed tree: every kernel group and the runtime libraries the layout
    /// names. Returns the kernel directory and `root`.
    fn installed(root: &Path) -> (PathBuf, PathBuf) {
        let kernels = root.join("inferground-kernels");
        for g in KERNEL_GROUPS {
            std::fs::create_dir_all(kernels.join("hy4").join(g)).unwrap();
        }
        for (i, g) in ["dense", "norm", "head", "router", "moe", "prefill", "stage-a"].iter().enumerate() {
            std::fs::write(kernels.join("hy4").join(g).join("manifest.json"), format!("{{\"g\":{i}}}")).unwrap();
        }
        let r = kernels.join("runtime");
        // One DeepEP kernel, as the collector ships it.
        let entry = kernels.join("hy4/deepep/cache/kernel.barrier.f599136be12e70af233aba042bc47ea8");
        std::fs::create_dir_all(&entry).unwrap();
        std::fs::write(entry.join("kernel.cu"), BARRIER_CU).unwrap();
        std::fs::write(entry.join("kernel.cubin"), b"cubin").unwrap();
        std::fs::write(
            kernels.join("hy4/deepep/manifest.json"),
            r#"{"kernels": [{"name": "barrier", "cache_key": "f599136be12e70af233aba042bc47ea8", "entry": "_Z7barrierv"}]}"#,
        )
        .unwrap();
        let mut files = vec![
            kernels.join("hy4/deepgemm-runtime/_C.so"),
            kernels.join("hy4/flashinfer-cubin/flashinfer_cubin/__init__.py"),
            r.join(CUTE_DSL_RUNTIME),
            r.join("cuda/nvidia/cu13/lib/libcudart.so.13"),
            r.join("nccl/nvidia/nccl/lib/libnccl.so.2"),
            r.join("tvm-ffi/tvm_ffi/lib/libtvm_ffi.so"),
        ];
        for lib in ["libc10.so", "libc10_cuda.so", "libtorch_cpu.so", "libtorch_cuda.so", "libtorch.so"] {
            files.push(r.join("torch/torch/lib").join(lib));
        }
        for w in CU13_WHEELS {
            std::fs::create_dir_all(r.join(w).join("nvidia/cu13/lib")).unwrap();
        }
        for d in ["cudnn/nvidia/cudnn/lib", "cusparselt/nvidia/cusparselt/lib", "nvshmem/nvidia/nvshmem/lib"] {
            std::fs::create_dir_all(r.join(d)).unwrap();
        }
        for f in files {
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, b"elf").unwrap();
        }
        (kernels, root.to_path_buf())
    }

    /// A DeepEP kernel source as the frozen cache holds it (the barrier kernel).
    const BARRIER_CU: &str = "// Includes' hash value: 05e98211a38710c1511b56e944da56c9\n\n\
#include <deep_ep/impls/barrier.cuh>\n\nusing namespace deep_ep::elastic;\n\n\
static void __instantiate_kernel() {\n    \
auto ptr = reinterpret_cast<void*>(&barrier_impl<true, 1, 512, 1, 8, 196500000000, true>);\n}\n";

    #[test]
    fn deepep_keys_are_the_ones_deepep_computes() {
        // Reference values from an internal DeepEP build script's generator,
        // which reproduces all 13 keys of the official cache from its kernel sources.
        assert_eq!(BARRIER_CU.len(), 266);
        assert_eq!(deepep_digest(b"abc"), "6cb682c2bda63e59351d88a9dce78d10");
        assert_eq!(
            deepep_key("barrier", Path::new("/e"), Path::new("/n"), BARRIER_CU.as_bytes()),
            "2531d19e136e6994d4e1cbcefd8d796b"
        );
        assert_ne!(
            deepep_key("barrier", Path::new("/e2"), Path::new("/n"), BARRIER_CU.as_bytes()),
            "2531d19e136e6994d4e1cbcefd8d796b"
        );
    }

    #[test]
    fn staging_an_install_writes_the_guard_its_table_and_the_rekeyed_cache() {
        let root = scratch("stage");
        let (kernels, _) = installed(&root);
        let layout = Layout::from_installed(&kernels, Path::new("/w")).unwrap();
        let run = root.join("run");
        let staged = stage_installed(&layout, &run, b"guard").unwrap();
        assert_eq!(staged.preloads[0], run.join("guard/no-compile.so"));
        assert_eq!(std::fs::read(&staged.preloads[0]).unwrap(), b"guard");
        assert_eq!(staged.preloads[1..], layout.preloads[..]);
        assert_eq!(staged.deepep_cache, run.join("deepep"));
        let roots = layout.roots.as_ref().unwrap();
        let key = deepep_key("barrier", &roots.deep_ep, &roots.nccl, BARRIER_CU.as_bytes());
        let dir = run.join(format!("deepep/cache/kernel.barrier.{key}"));
        assert_eq!(std::fs::read(dir.join("kernel.cubin")).unwrap(), b"cubin");
        let table = std::fs::read_to_string(staged.guard_table.as_ref().unwrap()).unwrap();
        let lines: Vec<&str> = table.lines().collect();
        // The placeholder toolkit: two executables that never run, and the roots name it.
        let cuda = run.join("cuda-identity");
        use std::os::unix::fs::PermissionsExt;
        for tool in ["nvcc", "cuobjdump"] {
            let mode = std::fs::metadata(cuda.join("bin").join(tool)).unwrap().permissions().mode();
            assert_eq!(mode & 0o111, 0o111, "{tool} is not executable");
            // What a user would see if one ran: this line's workers, no other model's.
            let script = std::fs::read_to_string(cuda.join("bin").join(tool)).unwrap();
            assert!(script.contains(&format!("{tool}: placeholder of the Hy4 workers, which never compile")), "{script}");
            assert!(!script.to_ascii_lowercase().contains("glm"), "{script}");
        }
        assert_eq!(staged.roots.as_ref().unwrap().cuda, cuda);
        assert_eq!(lines[0], format!("version\t{}/bin/nvcc --version 2>&1", cuda.display()));
        assert_eq!(
            lines[1],
            format!(
                "symbols\t{}/bin/cuobjdump -symbols {}/kernel.cubin 2>&1\tSTT_FUNC         STB_GLOBAL STO_ENTRY      _Z7barrierv",
                cuda.display(),
                dir.display()
            )
        );
        let env = worker_env(&staged, 0, &[]);
        let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(get("HY4_GUARD_TABLE"), Some(run.join("guard/table.tsv").display().to_string()));
        assert_eq!(get("CUDA_HOME"), Some(cuda.display().to_string()));
        assert_eq!(get("HY4_MOE_CUDA_ROOT"), Some(cuda.display().to_string()));
        assert_eq!(get("EP_JIT_CACHE_DIR"), Some(run.join("deepep").display().to_string()));
        assert!(get("LD_PRELOAD").unwrap().starts_with(&run.join("guard/no-compile.so").display().to_string()));
        assert!(stage_installed(&Layout::from_stage_manifest(&stage()).unwrap(), &run, b"g").is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("hy4-layout-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn an_installed_build_lays_out_every_artifact_under_the_kernel_directory() {
        let root = scratch("ok");
        let (kernels, _) = installed(&root);
        let layout = Layout::from_installed(&kernels, Path::new("/w/GLM-5.3")).unwrap();
        let g = kernels.join("hy4");
        assert_eq!(layout.checkpoint, PathBuf::from("/w/GLM-5.3"));
        assert_eq!(layout.moe.directory, g.join("moe"));
        assert_eq!(layout.moe.manifest_sha256, crate::mtp_head::sha256_hex(br#"{"g":4}"#));
        assert_eq!((layout.rope.clone(), layout.deepgemm_cache.clone()), (g.join("rope"), g.join("deepgemm")));
        // The vision tower's group is named where the build installs it, though this tree has
        // none: a launch with image input off starts without it, one with it on is refused.
        assert_eq!(layout.vit, Some(g.join("vit")));
        assert_eq!(layout.ihc, Some(g.join("ihc")));
        assert!(!g.join("vit").exists());
        let e = check_vision(&layout).unwrap_err();
        assert!(e.contains("the kernel group vit is not installed (") && e.ends_with(VISION_FIX), "{e}");
        // The official preload order after the guard (staged per run): the CUDA driver by name.
        let names: Vec<String> = layout.preloads.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(
            names,
            ["libcuda.so.1", "libcudart.so.13", "libnccl.so.2", "libc10.so", "libc10_cuda.so",
             "libtorch_cpu.so", "libtorch_cuda.so", "libtorch.so", "libtvm_ffi.so", "libpython3.12.so.1.0", "_C.so"]
        );
        assert!(!layout.preloads[0].is_absolute() && layout.preloads[1].is_absolute());
        assert_eq!(layout.nccl_library, kernels.join("runtime/nccl/nvidia/nccl/lib/libnccl.so.2"));
        assert!(layout.library_directories.iter().all(|d| d.starts_with(&kernels)));
        assert_eq!(layout.library_directories.len(), 15);
        let env = worker_env(&layout, 0, &[("HY4_MOE_CUDA_ROOT".into(), "/elsewhere".into())]);
        let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        assert_eq!(get("HY4_MOE_DEEPGEMM_ROOT"), Some(g.join("deepgemm-runtime").display().to_string()));
        assert_eq!(get("HY4_MOE_DEEP_EP_ROOT"), Some(g.join("deepep-runtime").display().to_string()));
        assert_eq!(get("HY4_MOE_NCCL_ROOT"), Some(kernels.join("runtime/nccl/nvidia/nccl").display().to_string()));
        // The toolkit is the launcher's (set when staging), never an inherited value.
        assert_eq!(get("HY4_MOE_CUDA_ROOT"), Some(String::new()));
        assert_eq!(env.iter().filter(|(n, _)| n == "HY4_MOE_CUDA_ROOT").count(), 1);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_missing_group_or_runtime_file_is_named() {
        let root = scratch("missing");
        let (kernels, _) = installed(&root);
        std::fs::remove_dir_all(kernels.join("hy4/deepep-runtime")).unwrap();
        let e = Layout::from_installed(&kernels, Path::new("/w")).unwrap_err();
        assert!(e.contains("kernel group deepep-runtime"), "{e}");
        // The refusals a user sees name this model and the build command, no other model.
        let plain = |e: &str, start: &str| {
            assert!(e.starts_with(start) && e.ends_with("; rebuild with ./build.sh --model hy4 --hw b200x8"), "{e}");
            assert!(!e.to_ascii_lowercase().contains("glm"), "{e}");
        };
        plain(&e, "Hy4 kernel group deepep-runtime is not installed (");
        std::fs::create_dir_all(kernels.join("hy4/deepep-runtime")).unwrap();
        std::fs::remove_file(kernels.join("runtime/torch/torch/lib/libtorch_cuda.so")).unwrap();
        let e = Layout::from_installed(&kernels, Path::new("/w")).unwrap_err();
        assert!(e.contains("libtorch_cuda.so"), "{e}");
        plain(&e, "Hy4 runtime file is not installed: ");
        std::fs::write(kernels.join("runtime/torch/torch/lib/libtorch_cuda.so"), b"elf").unwrap();
        let cudnn = kernels.join("runtime/cudnn/nvidia/cudnn/lib");
        let moved = root.join("cudnn-lib-aside");
        std::fs::rename(&cudnn, &moved).unwrap();
        let e = Layout::from_installed(&kernels, Path::new("/w")).unwrap_err();
        assert!(e.contains("cudnn/nvidia/cudnn/lib"), "{e}");
        plain(&e, "Hy4 runtime directory is not installed: ");
        std::fs::rename(&moved, &cudnn).unwrap();
        let manifest = kernels.join("hy4/dense/manifest.json");
        let kept = std::fs::read(&manifest).unwrap();
        std::fs::remove_file(&manifest).unwrap();
        let e = Layout::from_installed(&kernels, Path::new("/w")).unwrap_err();
        assert!(e.starts_with("Hy4 kernel group dense: ") && !e.to_ascii_lowercase().contains("glm"), "{e}");
        std::fs::write(&manifest, kept).unwrap();
        // What the sdk and norm assets leave to the wheels.
        std::fs::remove_file(kernels.join("runtime").join(CUTE_DSL_RUNTIME)).unwrap();
        let e = Layout::from_installed(&kernels, Path::new("/w")).unwrap_err();
        assert!(e.contains("libcute_dsl_runtime.so"), "{e}");
        std::fs::write(kernels.join("runtime").join(CUTE_DSL_RUNTIME), b"elf").unwrap();
        std::fs::remove_dir_all(kernels.join("hy4/flashinfer-cubin")).unwrap();
        let e = Layout::from_installed(&kernels, Path::new("/w")).unwrap_err();
        assert!(e.contains("kernel group flashinfer-cubin"), "{e}");
        assert!(Layout::from_installed(&kernels, Path::new("w")).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The worker's own bundle check (every member's bytes and sha against its manifest) on a
    /// real installed tree: `IG_HY4_INSTALL=<dir with inferground-kernels/>`.
    #[test]
    #[ignore = "needs IG_HY4_INSTALL"]
    fn an_installed_tree_passes_the_worker_bundle_check() {
        let install = PathBuf::from(std::env::var("IG_HY4_INSTALL").expect("IG_HY4_INSTALL"));
        let layout = Layout::from_installed(&install.join("inferground-kernels"), Path::new("/w")).unwrap();
        for (name, b) in [("dense", &layout.dense), ("norm", &layout.norm), ("head", &layout.head),
                          ("router", &layout.router), ("moe", &layout.moe), ("prefill", &layout.prefill),
                          ("stage-a", &layout.stage_a)] {
            let bundle = crate::forward_device::capacity_nn::Bundle {
                directory: b.directory.clone(),
                manifest_sha256: b.manifest_sha256.clone(),
            };
            let manifest = bundle.verify().unwrap_or_else(|e| panic!("{name}: {e}"));
            for key in ["deep_ep_root", "deepgemm_root", "nccl_root", "cuda_root"] {
                assert!(manifest.get(key).is_none(), "{name} still names {key}");
            }
        }
    }

    #[test]
    fn a_measured_stage_sets_no_root_variables() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        assert!(layout.roots.is_none());
        let env = worker_env(&layout, 0, &[]);
        assert!(env.iter().all(|(n, _)| !n.starts_with("HY4_MOE_")));
    }

    /// `bf16_attention_inputs` off is the build before the switch: the shipped revert table, its
    /// pools (917,120 with DFly2, 1,048,576 off) and floors (900,000 and 1,000,064), and a default
    /// launch serving 900,086 (pooled prefill on; 917,110 before its cut), 804,086 with Mega MoE on
    /// as well (its cut and 1,280 tokens by the measured terms).
    #[test]
    fn bf16_attention_inputs_off_keeps_the_shipped_sizing() {
        assert!(!B200X8.bf16_attention_inputs && revert_set(&B200X8) == RevertSet::Shipped);
        assert_eq!(with_bf16_attention_inputs(B200X8.clone(), false).unwrap(), B200X8);
        assert_eq!((B200X8.resident_tokens, context_limit(&B200X8)), (917_120, 917_110));
        assert_eq!((B200X8_DFLY_RESIDENT_TOKENS, B200X8_RESIDENT_TOKENS), (917_120, 1_048_576));
        for (dfly, rows) in [(true, 17_920), (true, 8192), (false, 8192), (false, 16_384)] {
            assert_eq!(default_pool_in(RevertSet::Shipped, dfly, rows), default_pool(dfly, rows), "{dfly} {rows}");
        }
        assert_eq!(dfly_resident_tokens_formula_in(RevertSet::Shipped), 1_005_696);
        assert_eq!(dfly_default_pool_in(RevertSet::Shipped), Ok(917_120));
        assert_eq!(
            (min_served_context(RevertSet::Shipped), dfly_min_resident_tokens(RevertSet::Shipped)),
            (MIN_SERVED_CONTEXT, DFLY_MIN_RESIDENT_TOKENS)
        );
        assert_eq!((MIN_SERVED_CONTEXT, DFLY_MIN_RESIDENT_TOKENS), (900_000, 1_000_064));
        let pooled = with_pooled_prefill(B200X8.clone(), true).unwrap();
        assert_eq!(context_limit(&pooled), 900_086);
        let launch = with_mega_moe(pooled, true).unwrap();
        assert_eq!((launch.resident_tokens, context_limit(&launch)), (804_096, 804_086));
        assert!(!pool_line(&launch, 804_086).contains("bf16_attention_inputs"));
    }

    /// `bf16_attention_inputs` on: the attention-inputs table's BF16 banks (4,389,640,192 B more than
    /// the shipped table's) come out of every default pool: 825,344 tokens with DFly2 at its 17,920
    /// step rows (a served context of 825,334), 992,640 with DFly2 off (994,560 by the formula, less
    /// the measured terms' 512 KiB for each of its 162 banks beyond the measured table's), and a
    /// default launch with pooled prefill serves 808,310, 710,518 with Mega MoE on as well (713,600
    /// tokens by the cuts, 3,072 fewer by the measured terms). Its floors are the table's own,
    /// 800,000 each, which its pools hold; the shipped floors would refuse them.
    #[test]
    fn bf16_attention_inputs_on_sizes_every_pool_for_its_table() {
        let set = RevertSet::AttentionInputs;
        let on = with_bf16_attention_inputs(B200X8.clone(), true).unwrap();
        assert!(on.bf16_attention_inputs && revert_set(&on) == set && is_default_pool(&on));
        assert_eq!((on.resident_tokens, context_limit(&on)), (825_344, 825_334));
        assert_eq!(B200X8.resident_tokens - on.resident_tokens, 91_776);
        assert_eq!(dfly_resident_tokens_formula_in(set), 913_920);
        assert_eq!(dfly_default_pool_in(set), Ok(825_344));
        assert_eq!((default_pool_in(set, false, 8192), default_pool_in(set, true, 8192)), (994_560, 913_920));
        assert_eq!((min_served_context(set), dfly_min_resident_tokens(set)), (800_000, 800_000));
        // The shipped floors refuse this table's pools; its own hold them.
        assert!(dfly_pool_from(RevertSet::Shipped, dfly_resident_tokens_formula_in(set)).is_err());
        assert_eq!(dfly_pool_from(set, 913_920), Ok(913_920));
        let low = dfly_pool_from(set, 799_872).unwrap_err();
        assert!(low.contains("below the floor of 800000") && low.contains("attention_inputs"), "{low}");
        // The default launch: pooled prefill, then Mega MoE (hy4-serve's order).
        let pooled = with_pooled_prefill(on.clone(), true).unwrap();
        assert_eq!((pooled.resident_tokens, context_limit(&pooled)), (808_320, 808_310));
        let launch = with_mega_moe(pooled.clone(), true).unwrap();
        assert_eq!((launch.resident_tokens, context_limit(&launch)), (710_528, 710_518));
        assert_eq!(measured_cut_tokens(&launch), 3_072);
        let line = pool_line(&launch, 710_518);
        assert!(is_default_pool(&launch) && line.contains("\"bf16_attention_inputs\":true"), "{line}");
        assert!(line.contains("\"measured_cut_tokens\":3072"), "{line}");
        // The switch on a launch whose pool the other switches already cut gives the same pool.
        let late = with_bf16_attention_inputs(with_mega_moe(with_pooled_prefill(B200X8.clone(), true).unwrap(), true).unwrap(), true);
        assert_eq!(late.unwrap(), launch);
        // DFly2 off: the full pool less the table's banks and their measured extra.
        let off = with_dfly(on.clone(), false, None, None).unwrap();
        assert_eq!((off.resident_tokens, off.chunk_rows, off.step_rows), (992_640, CHUNK_ROWS, 8192));
        assert_eq!(measured_cut_tokens(&off), 1_920);
        assert_eq!(with_dfly(off, true, None, None).unwrap(), on);
        // Step rows move the default pool of this table; a named pool stays as named.
        let wide = with_step_rows(on.clone(), Some(8192)).unwrap();
        assert_eq!(wide.resident_tokens, 913_920);
        let named = with_dfly(B200X8.clone(), true, None, Some(600_064)).unwrap();
        let named_on = with_bf16_attention_inputs(named, true).unwrap();
        assert_eq!(named_on.resident_tokens, 600_064);
        // Back off: the shipped pool again.
        assert_eq!(with_bf16_attention_inputs(on.clone(), false).unwrap(), B200X8);
        // The layer dump yields to this table's pool, never more than the default.
        let mut dump = on.clone();
        yield_pool_to_layer_dump(&mut dump);
        assert_eq!(dump.resident_tokens, layer_dump_resident_tokens_in(set, true, 17_920));
        assert!(dump.resident_tokens < on.resident_tokens);
    }

    /// The rank configuration carries `bf16_attention_inputs` only when it is on: off is byte for byte
    /// the configuration before the switch.
    #[test]
    fn the_bf16_attention_inputs_key_is_written_only_when_on() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let sync = Path::new("/dev/shm/s");
        let off = worker_config(&layout, &B200X8, 3, "s", "c", sync);
        assert!(off.get("bf16_attention_inputs").is_none());
        let on = with_bf16_attention_inputs(B200X8.clone(), true).unwrap();
        let config = worker_config(&layout, &on, 3, "s", "c", sync);
        assert_eq!(config["bf16_attention_inputs"], json!(true));
        assert_eq!(config["resident_tokens"], json!(825_344));
    }

    /// DFly2's pool: the default's formula with DFly2's bytes (weights, verify rows, the workspace's
    /// reserve), which alone never take it below its floor (1,000,000 tokens: 1,000,064 in pages; a
    /// formula below it refuses the start), and the overflow reserve of its 17,920 machine step rows
    /// (147,456 expert-aligned rows, 4,237,885,440 B): 917,120 tokens, a served context of 917,110
    /// at K = 5; with DFly2 off the pool is the full 1,048,576.
    #[test]
    fn the_dfly_pool_is_the_formula_above_the_floor() {
        use crate::forward_device::capacity::{cache_upper_bound, Options};
        let extra = crate::r5_native_dense::bf16_bank_extra_bytes_in(RevertSet::Shipped) as u64;
        let freed = WORKSPACE_SAVINGS + EMPTY_CACHE_RETURNED;
        assert_eq!(DFLY_MIN_RESIDENT_TOKENS, 1_000_064);
        assert_eq!(
            (DFLY_WEIGHT_BYTES, DFLY_VERIFY_ROW_BYTES, DFLY_WORKSPACE_RESERVE, DFLY_ADDED_BYTES),
            (3_390_113_024, 91_097_600, 356 << 20, 3_854_503_680)
        );
        assert_eq!(dfly_resident_tokens_formula(), 1_005_696);
        // The pool's formula with both reserves: 917,120 (the pool of DFly2's own bytes had 5,002,492 B
        // above its margin, which the reserve uses first).
        assert_eq!((B200X8_DFLY_RESIDENT_TOKENS, dfly_default_pool()), (917_120, Ok(917_120)));
        assert_eq!(B200X8.step_rows, 17_920);
        assert_eq!(crate::serve_scheduler::worst_grouped_rows(17_920), 147_456);
        assert_eq!(crate::serve_scheduler::overflow_reserve_bytes(17_920), 147_456 * 28_740);
        assert_eq!(context_limit(&B200X8), 917_110);
        // Without the verify rows (the weights and the reserve alone): 1,007,616.
        let without_rows = resident_tokens_for(extra + DFLY_WEIGHT_BYTES + DFLY_WORKSPACE_RESERVE, freed);
        assert_eq!(round_to_tier(without_rows, KV_POOL_TIER), 1_007_616);
        assert_eq!(B200X8_RESIDENT_TOKENS, 1_048_576);
        // DFly2 on by default, K = 5, on its pool; off, the full pool.
        assert_eq!((DFLY_BY_DEFAULT, DFLY_DEFAULT_DRAFTS), (true, 5));
        assert_eq!((B200X8.dfly, B200X8.mtp_drafts, B200X8.resident_tokens), (true, 5, B200X8_DFLY_RESIDENT_TOKENS));
        assert_eq!(
            (default_pool(true, 17_920), default_pool(true, 8192), default_pool(false, 8192)),
            (917_120, 1_005_696, 1_048_576)
        );
        // The reserve takes the pool down by its bytes less that slack, in whole pages: 4,237,885,440
        // B / 47,832 B a token is 88,601 tokens; 88,576 with the slack.
        assert_eq!(default_pool(true, 8192) - default_pool(true, 17_920), 88_576);
        // A workspace of 617 MiB or less keeps the formula at the floor; 618 MiB (or the former 768
        // MiB placeholder, 996,736) would refuse the start.
        let formula = |reserve: u64| {
            round_to_tier(resident_tokens_for(extra + DFLY_WEIGHT_BYTES + DFLY_VERIFY_ROW_BYTES + reserve, freed), KV_POOL_TIER)
        };
        assert_eq!((formula(617 << 20), formula(618 << 20), formula(768 << 20)), (1_000_064, 999_936, 996_736));
        assert_eq!(dfly_pool_from(RevertSet::Shipped, 1_000_064), Ok(1_000_064));
        let refused = dfly_pool_from(RevertSet::Shipped, 999_936).unwrap_err();
        assert!(refused.contains("999936") && refused.contains("below the floor of 1000064"), "{refused}");
        // The vision-on startup bound at DFly2's pool of 8,192 machine step rows against the free
        // memory the measured run and this build's constants give: 139,220,220 B to spare, the 128
        // MiB margin kept.
        let options = Options {
            rank: 0,
            resident_tokens: default_pool(true, 8192),
            chunk_rows: 4096,
            score_bytes: 536_870_912,
            active_per_rank: 32,
            mtp: false,
            mtp_drafts: DFLY_DRAFTS as u8,
            verify_graph: false,
            verify_shared_overlap: false,
            dfly: true,
            batch_invariant: true,
            share_qkv_gate_quant: false,
            static_sparse_decode: false,
            vision_reserve_bytes: crate::serve_vision::VisionBudget::for_largest_image().total(),
            step_rows: 8192,
            pooled_prefill: false,
        };
        options.validate().unwrap();
        assert_eq!(options.output_rows(), 32 * (1 + DFLY_DRAFTS));
        let main = crate::serving_mla::required_bytes_fp8_layers(options.resident_tokens, 4096, false).unwrap() as u64;
        let bound = cache_upper_bound(&options, main);
        let off = Options { dfly: false, mtp_drafts: 1, ..options };
        assert_eq!(bound - cache_upper_bound(&off, main), DFLY_WORKSPACE_RESERVE);
        let free = MEASURED_FREE_BEFORE_CACHE + freed - extra - DFLY_WEIGHT_BYTES - DFLY_VERIFY_ROW_BYTES;
        assert_eq!(free - bound, 139_220_220);
        assert!(free - bound >= KV_POOL_MARGIN);
        // At the default 17,920 machine step rows the bound holds the overflow block as well, on the
        // smaller pool: the margin stays (the pool's pages round it up a little).
        let wide = Options { resident_tokens: B200X8_DFLY_RESIDENT_TOKENS, step_rows: 17_920, ..options };
        wide.validate().unwrap();
        let wide_main = crate::serving_mla::required_bytes_fp8_layers(wide.resident_tokens, 4096, false).unwrap() as u64;
        let wide_bound = cache_upper_bound(&wide, wide_main);
        assert_eq!(
            wide_bound - cache_upper_bound(&Options { step_rows: 8192, ..wide }, wide_main),
            crate::serve_scheduler::overflow_reserve_bytes(17_920)
        );
        assert_eq!(free - wide_bound, 138_102_012);
        assert!(free - wide_bound >= KV_POOL_MARGIN);
        // Every K: the same pool and the same startup bound (both sized for the largest K).
        for k in 1..=DFLY_DRAFTS as u8 {
            let d = with_dfly(B200X8.clone(), true, Some(k), None).unwrap();
            assert_eq!((d.mtp_drafts, d.resident_tokens, d.step_rows), (k, B200X8_DFLY_RESIDENT_TOKENS, 17_920), "K = {k}");
            let at_k = Options { mtp_drafts: k, resident_tokens: d.resident_tokens, ..wide };
            at_k.validate().unwrap();
            assert_eq!(cache_upper_bound(&at_k, wide_main), wide_bound, "K = {k}");
        }
    }

    /// `with_dfly`: on sets DFly2, its depth K (1 to 5, default 5) and its pool (or the one named),
    /// the same pool for every K; off clears DFly2, refuses a depth and takes the full pool back from
    /// DFly2's default pool (a named or smaller pool stays). The defaults are DFly2's, K = 5.
    #[test]
    fn with_dfly_sets_the_drafts_and_the_pool() {
        let on = with_dfly(B200X8.clone(), true, None, None).unwrap();
        assert_eq!((on.dfly, on.mtp_drafts, on.resident_tokens), (true, 5, B200X8_DFLY_RESIDENT_TOKENS));
        assert!(!on.verify_graph && !on.lookup_drafts);
        assert_eq!(on, B200X8, "the defaults are DFly2's");
        for k in 1..=5 {
            let d = with_dfly(B200X8.clone(), true, Some(k), None).unwrap();
            assert_eq!(d, Defaults { mtp_drafts: k, ..B200X8.clone() }, "K = {k}");
        }
        for k in [0, 6, 7] {
            assert!(with_dfly(B200X8.clone(), true, Some(k), None).unwrap_err().contains("1 to 5"), "K = {k}");
        }
        assert_eq!(with_dfly(B200X8.clone(), true, Some(3), Some(786_432)).unwrap().resident_tokens, 786_432);
        // A smaller pool already set (the layer dump's) is kept.
        let small = Defaults { resident_tokens: 4096, ..B200X8.clone() };
        assert_eq!(with_dfly(small.clone(), true, None, None).unwrap().resident_tokens, 4096);
        assert_eq!(with_dfly(small, false, None, None).unwrap().resident_tokens, 4096);
        // Off: the full pool, no drafts; a named pool; a depth is refused.
        let off = with_dfly(B200X8.clone(), false, None, None).unwrap();
        assert_eq!(
            off,
            Defaults {
                dfly: false,
                mtp_drafts: 0,
                resident_tokens: B200X8_RESIDENT_TOKENS,
                chunk_rows: 4096,
                step_rows: 8192,
                ..B200X8.clone()
            }
        );
        // Rows per step follow the mode from its default (2,240 on, 4,096 off); any other value stays.
        assert_eq!((B200X8.chunk_rows, default_chunk_rows(true), default_chunk_rows(false)), (2240, 2240, 4096));
        let set = Defaults { chunk_rows: 1024, ..B200X8.clone() };
        assert_eq!(with_dfly(set.clone(), false, None, None).unwrap().chunk_rows, 1024);
        assert_eq!(with_dfly(Defaults { chunk_rows: 1024, ..off.clone() }, true, None, None).unwrap().chunk_rows, 1024);
        assert_eq!(with_dfly(B200X8.clone(), false, None, Some(786_432)).unwrap().resident_tokens, 786_432);
        assert!(with_dfly(B200X8.clone(), false, Some(3), None).is_err());
        // Off and on again: the DFly2 defaults.
        assert_eq!(with_dfly(off.clone(), true, None, None).unwrap(), B200X8);
        assert_eq!(with_dfly(off.clone(), false, None, None).unwrap(), off);
        let line = pool_line(&on, context_limit(&on));
        let value: Value = serde_json::from_str(line.strip_prefix("HY4_KV_POOL ").unwrap()).unwrap();
        assert_eq!(
            value,
            json!({"speculative":"dfly","resident_tokens":917_120,"context_limit":917_110,"drafts":5,"prefill_drafts":0,
                "backlog_tokens":4096,"step_rows":17_920,"overflow_reserve":4_237_885_440u64})
        );
        let three = with_backlog_drafts(with_dfly(B200X8.clone(), true, Some(3), None).unwrap(), Some(2), Some(0)).unwrap();
        let value: Value = serde_json::from_str(pool_line(&three, context_limit(&three)).strip_prefix("HY4_KV_POOL ").unwrap()).unwrap();
        assert_eq!(
            value,
            json!({"speculative":"dfly","resident_tokens":917_120,"context_limit":917_114,"drafts":3,"prefill_drafts":2,
                "backlog_tokens":0,"step_rows":17_920,"overflow_reserve":4_237_885_440u64})
        );
        let line = pool_line(&off, context_limit(&off));
        let value: Value = serde_json::from_str(line.strip_prefix("HY4_KV_POOL ").unwrap()).unwrap();
        assert_eq!(
            value,
            json!({"speculative":"off","resident_tokens":1_048_576,"context_limit":1_048_576,"drafts":0,"step_rows":8192,
                "overflow_reserve":0})
        );
    }

    /// The machine step rows: 16,384 by default with DFly2 on and 8,192 off (no reserve, the rank
    /// configuration without a key, byte for byte); a launch's own value moves the default pool by
    /// its overflow reserve (a named pool stays), and one whose served context would fall below
    /// 900,000, or outside one row per rank to 8 x 4,096, is refused. The worker reads the key back.
    #[test]
    fn step_rows_move_the_default_pool_by_their_overflow_reserve() {
        assert_eq!((default_step_rows(true), default_step_rows(false), MIN_SERVED_CONTEXT), (17_920, 8192, 900_000));
        let off = with_dfly(B200X8.clone(), false, None, None).unwrap();
        assert_eq!((off.step_rows, off.resident_tokens), (8192, 1_048_576));
        // DFly2 at 8,192: no reserve, DFly2's own pool; and back to 17,920.
        let narrow = with_step_rows(B200X8.clone(), Some(8192)).unwrap();
        assert_eq!((narrow.resident_tokens, context_limit(&narrow)), (1_005_696, 1_005_686));
        assert_eq!(with_step_rows(narrow.clone(), Some(17_920)).unwrap(), B200X8);
        // The largest step rows whose served context holds 900,000, and the refusal past it.
        let wide = with_step_rows(B200X8.clone(), Some(20_480)).unwrap();
        assert!(context_limit(&wide) >= MIN_SERVED_CONTEXT, "{}", context_limit(&wide));
        let e = with_step_rows(B200X8.clone(), Some(24_576)).unwrap_err();
        assert!(e.starts_with("[scheduler] step_rows = 24576") && e.contains("below 900000"), "{e}");
        // Off, the same reserve takes the full pool down less (its formula had more to spare).
        // There the formula, not the 1M cap, sets the pool, and the measured base shortfall takes
        // one tier more (`measured_pool`).
        let off_wide = with_step_rows(off.clone(), Some(16_384)).unwrap();
        assert_eq!(off_wide.resident_tokens, default_pool(false, 16_384) - KV_POOL_TIER);
        assert_eq!(off_wide.resident_tokens, measured_pool(false, 16_384, false, false));
        assert!(off_wide.resident_tokens < 1_048_576 && context_limit(&off_wide) >= MIN_SERVED_CONTEXT);
        // A named pool stays.
        let named = with_dfly(B200X8.clone(), true, None, Some(786_432)).unwrap();
        assert_eq!(with_step_rows(named, Some(8192)).unwrap().resident_tokens, 786_432);
        for bad in [0, 7, 32_769] {
            assert!(with_step_rows(B200X8.clone(), Some(bad)).unwrap_err().contains("8 to 32768"), "{bad}");
        }
        assert_eq!(with_step_rows(B200X8.clone(), None).unwrap(), B200X8);
        // The rank configuration: the key with other rows than 8,192 only (`capacity_worker`'s
        // `the_step_rows_reach_the_runtime_options` reads it back).
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let write = |d: &Defaults| worker_config(&layout, d, 2, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        assert_eq!(write(&B200X8)["step_rows"], json!(17_920));
        assert!(write(&narrow).get("step_rows").is_none() && write(&off).get("step_rows").is_none());
    }

    /// DFly2's backlog-gated depth: prefill drafts 0 to K (default 0) and a backlog (default
    /// 8,192 tokens), with DFly2 on only; the rank configuration's service carries both with DFly2
    /// on, neither off.
    #[test]
    fn backlog_drafts_take_zero_to_k_with_dfly_only() {
        assert_eq!((B200X8.prefill_drafts, DFLY_DEFAULT_PREFILL_DRAFTS), (0, 0));
        assert_eq!((B200X8.backlog_tokens, DFLY_DEFAULT_BACKLOG_TOKENS), (4096, 4096));
        for k in 1..=5u8 {
            let on = with_dfly(B200X8.clone(), true, Some(k), None).unwrap();
            for n in 0..=k {
                assert_eq!(with_backlog_drafts(on.clone(), Some(n), None).unwrap().prefill_drafts, n);
            }
            assert!(with_backlog_drafts(on.clone(), Some(k + 1), None).unwrap_err().contains(&format!("0 to {k}")));
            let d = with_backlog_drafts(on, None, Some(0)).unwrap();
            assert_eq!((d.prefill_drafts, d.backlog_tokens), (0, 0));
        }
        let off = with_dfly(B200X8.clone(), false, None, None).unwrap();
        assert!(with_backlog_drafts(off.clone(), Some(0), None).is_err());
        assert!(with_backlog_drafts(off.clone(), None, Some(8192)).is_err());
        let d = with_backlog_drafts(off, None, None).unwrap();
        assert_eq!((d.prefill_drafts, d.backlog_tokens), (0, 4096));
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let write = |d: &Defaults| worker_config(&layout, d, 2, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        let two = with_backlog_drafts(B200X8.clone(), Some(2), Some(100)).unwrap();
        let service = write(&two)["service"].clone();
        assert_eq!((service["prefill_drafts"].clone(), service["backlog_tokens"].clone()), (json!(2), json!(100)));
        let service = write(&with_dfly(two, false, None, None).unwrap())["service"].clone();
        assert!(service.get("prefill_drafts").is_none() && service.get("backlog_tokens").is_none());
    }

    /// The context a launch holds is its pool less the positions a request reserves past its prompt
    /// and new tokens (2K with DFly2): a request of exactly that length reserves at most the pool,
    /// one token more reserves past it. Off, the full context.
    #[test]
    fn the_context_limit_leaves_the_reservation_extra_inside_the_pool() {
        for k in 1..=5u8 {
            let d = with_dfly(B200X8.clone(), true, Some(k), None).unwrap();
            assert_eq!(reservation_extra(&d), 2 * u32::from(k));
            let limit = context_limit(&d);
            assert_eq!(limit, B200X8_DFLY_RESIDENT_TOKENS - 2 * u32::from(k), "K = {k}");
            for prompt in [1usize, 4096, limit as usize - 1] {
                let count = limit - prompt as u32;
                let fits = crate::serve_scheduler::reservation(prompt, count + reservation_extra(&d));
                assert!(fits <= u64::from(d.resident_tokens), "K = {k} prompt {prompt}");
                let over = crate::serve_scheduler::reservation(prompt, count + 1 + reservation_extra(&d));
                assert!(over > u64::from(d.resident_tokens), "K = {k} prompt {prompt}");
            }
        }
        assert_eq!(context_limit(&B200X8), 917_110);
        let off = with_dfly(B200X8.clone(), false, None, None).unwrap();
        assert_eq!((reservation_extra(&off), context_limit(&off)), (0, 1_048_576));
    }

    /// A rank configuration with DFly2 on carries `dfly`, its K drafts, no `mtp` and the DFly2 pool,
    /// and the worker reads it back as such; off, the configuration has no `dfly` key at all.
    #[test]
    fn the_dfly_key_is_written_only_when_on_and_the_worker_reads_it() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let write = |d: &Defaults| worker_config(&layout, d, 2, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        let off = write(&with_dfly(B200X8.clone(), false, None, None).unwrap());
        assert!(off.get("dfly").is_none());
        assert_eq!((off["mtp"].clone(), off["mtp_drafts"].clone()), (json!(false), json!(1)));
        let three = write(&with_dfly(B200X8.clone(), true, Some(3), None).unwrap());
        assert_eq!((three["mtp_drafts"].clone(), three["resident_tokens"].clone()), (json!(3), json!(B200X8_DFLY_RESIDENT_TOKENS)));
        let on = write(&B200X8);
        assert_eq!(
            (on["dfly"].clone(), on["mtp"].clone(), on["mtp_drafts"].clone(), on["verify_graph"].clone()),
            (json!(true), json!(false), json!(5), json!(false))
        );
        assert_eq!(on["resident_tokens"], json!(B200X8_DFLY_RESIDENT_TOKENS));
        assert_eq!((on["chunk_rows"].clone(), on["service"]["prefill_drafts"].clone()), (json!(2240), json!(0)));
        // Everything else is the configuration with DFly2 off.
        let mut rest = on.clone();
        rest.as_object_mut().unwrap().remove("dfly");
        rest["service"].as_object_mut().unwrap().remove("prefill_drafts");
        rest["service"].as_object_mut().unwrap().remove("backlog_tokens");
        rest["mtp_drafts"] = off["mtp_drafts"].clone();
        rest["resident_tokens"] = off["resident_tokens"].clone();
        rest["chunk_rows"] = off["chunk_rows"].clone();
        assert_eq!((on["step_rows"].clone(), off.get("step_rows")), (json!(17_920), None));
        rest.as_object_mut().unwrap().remove("step_rows");
        assert_eq!(off["chunk_rows"], json!(4096));
        assert_eq!(rest, off);
    }

    #[test]
    fn mega_moe_takes_its_bytes_out_of_the_pool_and_sets_the_worker_switch_only_when_on() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let launch = |d: &Defaults, inherited: &[(String, String)]| {
            prepare_launch(
                &layout,
                d,
                Path::new("/x/bin/ig-hy4-serve"),
                &["worker"],
                Path::new("/run/hy4"),
                Path::new("/dev/shm/s"),
                &"0".repeat(32),
                &"1".repeat(40),
                inherited,
            )
        };
        let switch = |p: &Prepared| -> Vec<Option<String>> {
            p.spec.workers.iter().map(|w| w.env.iter().find(|(k, _)| k == MEGA_MOE_ENV).map(|(_, v)| v.clone())).collect()
        };
        // Off (the default) changes nothing: no cut, no worker variable.
        assert!(!B200X8.mega_moe && mega_cut_tokens(&B200X8) == 0);
        assert_eq!(with_mega_moe(B200X8.clone(), false).unwrap().resident_tokens, B200X8.resident_tokens);
        assert_eq!(switch(&launch(&B200X8, &[])), vec![None; RANKS]);
        assert!(!pool_line(&B200X8, 0).contains("mega"));
        // On: the buffer, the scales of 78 banks and the slack, in whole pool tiers.
        let pooled = with_pooled_prefill(B200X8.clone(), true).unwrap();
        let d = with_mega_moe(pooled.clone(), true).unwrap();
        let cut = mega_cut_tokens(&d);
        assert_eq!((MEGA_MOE_ADDED_BYTES, cut, MEGA_MOE_ROWS), (4_527_808_896, 94_720, 3840));
        assert!(u64::from(cut) * KV_BYTES_PER_TOKEN >= MEGA_MOE_ADDED_BYTES && cut.is_multiple_of(KV_POOL_TIER));
        assert!(d.mega_moe && is_default_pool(&d));
        // On the default pool the measured terms take 1,280 tokens more than the cut
        // (`measured_pool`): 804,096, a served context of 804,086.
        assert_eq!(measured_cut_tokens(&d), 1_280);
        assert_eq!(d.resident_tokens, pooled.resident_tokens - cut - 1_280);
        assert_eq!((context_limit(&d), context_limit(&pooled) - context_limit(&d)), (804_086, cut + 1_280));
        assert_eq!(switch(&launch(&d, &[])), vec![Some("1".to_owned()); RANKS]);
        assert!(pool_line(&d, 0).contains("\"mega_moe\":true") && pool_line(&d, 0).contains("\"mega_moe_tokens\":94720"));
        assert!(pool_line(&d, 0).contains("\"measured_cut_tokens\":1280") && !pool_line(&pooled, 0).contains("measured"));
        // A named pool takes the cut alone.
        let named = with_mega_moe(Defaults { resident_tokens: 899_968, ..pooled.clone() }, true).unwrap();
        assert_eq!(named.resident_tokens, 899_968 - cut);
        assert_eq!(measured_cut_tokens(&named), 0);
        // Applying it twice takes the bytes once.
        assert_eq!(with_mega_moe(d.clone(), true).unwrap().resident_tokens, d.resident_tokens);
        // The launch decides: a listed variable of the launching process never reaches a worker.
        let listed = vec![
            ("HY4_SERVE_INHERIT_ENV".to_owned(), MEGA_MOE_ENV.to_owned()),
            (MEGA_MOE_ENV.to_owned(), "1".to_owned()),
        ];
        assert_eq!(switch(&launch(&B200X8, &listed)), vec![None; RANKS]);
        // The worker configuration is the one off writes, but the pool.
        let write = |d: &Defaults| worker_config(&layout, d, 2, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        let (mut on, off) = (write(&d), write(&pooled));
        on["resident_tokens"] = off["resident_tokens"].clone();
        assert_eq!(on, off);
        // Refused: steps outside the extend mode, the verify graph, more rows than one call takes,
        // and a pool no larger than the cut.
        assert!(with_mega_moe(Defaults { batch_invariant: false, ..B200X8.clone() }, true).is_err());
        assert!(with_mega_moe(Defaults { verify_graph: true, ..B200X8.clone() }, true).is_err());
        let wide = with_mega_moe(Defaults { chunk_rows: 4096, ..B200X8.clone() }, true).unwrap_err();
        assert!(wide.contains("3840") && wide.contains("4096"), "{wide}");
        assert!(with_mega_moe(Defaults { chunk_rows: 3840, ..B200X8.clone() }, true).is_ok());
        assert!(with_mega_moe(Defaults { resident_tokens: 94_720, ..B200X8.clone() }, true).is_err());
        assert_eq!(with_mega_moe(Defaults { resident_tokens: 94_848, ..B200X8.clone() }, true).unwrap().resident_tokens, 128);
    }

    /// The measured startups behind [`measured_pool`] (the table above [`MEASURED_BASE_SHORTFALL`])
    /// and two on a larger revert table (every layer's QkvA and QueryB, all of layer 0's: the
    /// attention-inputs set's table), each replayed at the pool this build gives its switches and
    /// revert set: every one keeps [`KV_POOL_MARGIN`].
    /// The released pools these starts ran on stay where the measured terms allow them (the
    /// shipped default among them); the larger table's two starts, which refused (DFly2 off) or
    /// fell back from pooled prefill (DFly2 on), get smaller pools.
    #[test]
    fn measured_pool_replays_every_measured_start_with_the_margin() {
        use crate::weights::{Bf16Family, Bf16Revert};
        const LARGER: &[Bf16Revert] = &[
            Bf16Revert { first: 0, last: 0, families: &Bf16Family::ALL },
            Bf16Revert { first: 1, last: 77, families: &[Bf16Family::QkvA, Bf16Family::QueryB, Bf16Family::SharedExperts] },
        ];
        // The starts' tables are the two revert sets' tables, row by row.
        assert_eq!((RevertSet::Shipped.table(), RevertSet::AttentionInputs.table()), (MEASURED_TABLE, LARGER));
        let banks = crate::r5_native_dense::bf16_bank_count_in_table;
        assert_eq!((banks(MEASURED_TABLE), banks(LARGER)), (154, 316));
        // (revert set, DFly2, pooled prefill, Mega MoE, pool the start ran on, its slack in bytes, the pool now)
        type Start = (RevertSet, bool, bool, bool, u32, i64, u32);
        let (shipped_set, larger) = (RevertSet::Shipped, RevertSet::AttentionInputs);
        let starts: [Start; 8] = [
            (shipped_set, false, false, false, 1_048_576, 1_936_822_268, 1_048_576),
            (shipped_set, true, false, false, 917_120, 1_011_193_852, 917_120),
            (shipped_set, false, true, false, 1_031_552, 1_323_609_084, 1_031_552),
            (shipped_set, true, true, false, 900_096, 397_980_668, 900_096),
            (shipped_set, false, true, true, 936_832, 1_120_087_036, 936_832),
            (shipped_set, true, true, true, 805_376, 77_915_132, 804_096),
            (larger, true, true, true, 713_600, -1_286_148, 710_528),
            (larger, false, true, true, 882_816, -767_347_716, 863_872),
        ];
        let per = KV_BYTES_PER_TOKEN as i64;
        let available = (MEASURED_FREE_BEFORE_CACHE + WORKSPACE_SAVINGS + EMPTY_CACHE_RETURNED) as i64;
        for (i, &(set, dfly, pooled, mega, ran, slack, expect)) in starts.iter().enumerate() {
            let rows = default_step_rows(dfly);
            // The start ran on its released pool.
            let mut released = default_pool_in(set, dfly, rows);
            released -= if pooled { 17_024 } else { 0 } + if mega { 94_720 } else { 0 };
            assert_eq!(released, ran, "start {i}");
            let pool = launch_default_pool_in(set, dfly, rows, pooled, mega);
            assert_eq!(pool, expect, "start {i}");
            let at_pool = slack + i64::from(ran) * per - i64::from(pool) * per;
            assert!(at_pool >= KV_POOL_MARGIN as i64, "start {i}: {at_pool} B of slack at {pool}");
            // The measured terms predict the shipped table's starts to the byte (the first, second,
            // third, fifth and sixth set them; the fourth is predicted) and the larger table's with
            // no more slack than it had.
            let need = (VISION_ON_BOUND_AT_1M + measured_added_in(set, dfly, rows, pooled, mega)) as i64;
            let predicted = available - need + (1_048_576 - i64::from(ran)) * per;
            if set == shipped_set {
                assert_eq!(predicted, slack, "start {i}");
            } else {
                assert!(predicted <= slack && slack - predicted < 6 << 20, "start {i}: {predicted} vs {slack}");
            }
        }
        // The shipped default launch: 900,096 tokens, a served context of 900,086, no measured cut.
        let shipped = with_pooled_prefill(B200X8.clone(), POOLED_PREFILL_BY_DEFAULT).unwrap();
        let shipped = with_mega_moe(shipped, MEGA_MOE_BY_DEFAULT).unwrap();
        assert_eq!((shipped.resident_tokens, context_limit(&shipped), measured_cut_tokens(&shipped)), (900_096, 900_086, 0));
        assert!(!pool_line(&shipped, context_limit(&shipped)).contains("measured"));
        assert_eq!(measured_pool(true, default_step_rows(true), true, false), 905_600);
    }

    #[test]
    fn pooled_prefill_takes_the_scratch_out_of_the_pool_and_writes_its_key_only_when_on() {
        let layout = Layout::from_stage_manifest(&stage()).unwrap();
        let write = |d: &Defaults| worker_config(&layout, d, 2, &"0".repeat(32), &"1".repeat(40), Path::new("/dev/shm/s"));
        let scratch = crate::cp_plan::CP_SCRATCH_TOKENS as u32;
        let cut = scratch + crate::cp_plan::CP_EXCHANGE_TOKENS as u32;
        // Off (the default) changes nothing.
        const { assert!(!B200X8.pooled_prefill) };
        assert_eq!(with_pooled_prefill(B200X8.clone(), false).unwrap().resident_tokens, B200X8.resident_tokens);
        let off = write(&B200X8);
        assert!(off.get("pooled_prefill").is_none());
        // On: the default pool less the scratch region, still the default pool for the served length.
        let d = with_pooled_prefill(B200X8.clone(), true).unwrap();
        assert!(d.pooled_prefill && is_default_pool(&d) && is_default_pool(&B200X8));
        assert_eq!((d.resident_tokens, scratch_tokens(&d)), (B200X8_DFLY_RESIDENT_TOKENS - cut, scratch));
        assert_eq!(context_limit(&d), context_limit(&B200X8) - cut);
        assert!(context_limit(&d) >= MIN_SERVED_CONTEXT);
        assert!(pool_line(&d, 0).contains("\"scratch_tokens\":16384") && !pool_line(&B200X8, 0).contains("scratch"));
        // Applying it twice takes the region once.
        assert_eq!(with_pooled_prefill(d.clone(), true).unwrap().resident_tokens, d.resident_tokens);
        let on = write(&d);
        assert_eq!(on["pooled_prefill"], json!(true));
        // Everything else is the configuration off, but the pool.
        let mut rest = on.clone();
        rest.as_object_mut().unwrap().remove("pooled_prefill");
        rest["resident_tokens"] = off["resident_tokens"].clone();
        assert_eq!(rest, off);
        // A named pool gives up the region too; one no larger than it is refused.
        let named = Defaults { resident_tokens: 65_536, ..B200X8.clone() };
        assert_eq!(with_pooled_prefill(named, true).unwrap().resident_tokens, 65_536 - cut);
        assert!(with_pooled_prefill(Defaults { resident_tokens: cut, ..B200X8.clone() }, true).is_err());
    }

    #[test]
    fn eos_ids_take_integers_and_lists() {
        assert_eq!(eos_of(&json!([120025, 120020])).unwrap(), vec![120025, 120020]);
        assert_eq!(eos_of(&json!(5)).unwrap(), vec![5]);
        assert_eq!(eos_of(&Value::Null).unwrap(), Vec::<u32>::new());
        assert!(eos_of(&json!([120832])).is_err());
        assert!(eos_of(&json!("x")).is_err());
        assert_eq!(SOURCE_COMMIT.len(), 40);
    }
}
