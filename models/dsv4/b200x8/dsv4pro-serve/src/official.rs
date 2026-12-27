//! The official configuration without environment variables.
//!
//! Today the Pro worker reads its switches from the environment, and the
//! official launcher sets about seventy of them. The frozen official
//! configuration is r3u (`scripts/dsv4/frozen/pro-r3u.env`, 64 behaviour
//! switches, plus a per-machine file with the CPU pins and
//! artifact paths; recipe `inferground-frozen-r3u-w4a8`, the 11-21 freeze
//! tree, official 8,621 / 8,595 tok/s). An internal release tool checks
//! the table against that recipe. Under `inferground serve` a user
//! sets none: the backend derives every worker variable from the resolved
//! scheduler table ([`worker_env`]) and passes it at spawn, so a plain
//! `inferground serve` runs the official configuration and the user-facing
//! knobs are the `[scheduler]` keys of [`crate::profile::sched_defaults`]
//! (precedence: CLI > `INFERGROUND_*` > `--config` > [`DEFAULT_CONFIG`] > profile
//! constants).
//!
//! Each recipe variable has one [`Disposition`] (reviewed by the Pro
//! optimization line on 2026-11-18); tests check the table against the
//! recipe values, so a switch can neither be lost nor ship unclassified.

use inferground_backend::ConfigTable;

/// The model x hardware default configuration compiled into the binary: the
/// official run's tunables (`Backend::default_config`).
pub const DEFAULT_CONFIG: &str = include_str!("../defaults/b200x8.toml");

/// Graph geometry the official B32 decode graphs are generated for.
pub const OFFICIAL_SLOTS_PER_OWNER: u64 = 32;
pub const OFFICIAL_MAX_CONTEXT: u64 = 9472;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Disposition {
    /// Set from a `[scheduler]` key: the variable gets `value` when the key
    /// is true (booleans), or the key's value when `value` is `"{}"`.
    Sched(&'static str),
    /// The official code path; set unconditionally. After the freeze these
    /// switches become the code default and the variable disappears.
    AlwaysOn,
    /// Bound to the graph geometry of the K-class assets (32 slots x 9472):
    /// set only at that geometry; X1-X4 regenerate the graphs per geometry
    /// and turn these into geometry-derived values.
    Geometry,
    /// The worker main-thread CPUs, one per rank: from `main_cpus`
    /// (`"auto"` derives them from the topology, see [`derive_pinning`]).
    Pinning,
    /// Read by the serving process itself, not by the workers (the batcher
    /// pins its scheduler thread): the P line passes the key's value.
    ServeProcess(&'static str),
    /// Diagnostics that the official run recorded; not set by default. They
    /// do not change results and cost a little time, so a -2% comparison has
    /// to run both sides with the same setting.
    Diagnostic,
    /// Removed by the integration (the 8192-only gate, the in-lease JIT).
    Removed,
    /// Off in the frozen official configuration and turned on by a boolean
    /// `[scheduler]` key (as [`Sched`]): a serving feature the official
    /// recipe predates (form B's prefix cache).
    Feature(&'static str),
}

use Disposition::*;

/// (variable, official value, disposition), in recipe order.
pub const RECIPE_SWITCHES: &[(&str, &str, Disposition)] = &[
    ("IG_PRO_BATCHED_RESTORE", "1", AlwaysOn),
    ("IG_PRO_C4_NO_SHADOW", "1", AlwaysOn),
    // E-19c: the worker half of the prefill chain (pairs with R2_PRO_PREFILL_CHAIN).
    ("IG_PRO_CHAIN_READ_AHEAD", "1", Sched("prefill_chain")),
    ("IG_PRO_DECODE_BORROWED_OUTPUT", "1", AlwaysOn),
    ("IG_PRO_EXPERT_MMAP", "1", AlwaysOn),
    // Pairs with the e3 FlashMLA bridge of the packed-attention asset.
    ("DS_PRO_FLASHMLA_ASYNC", "1", AlwaysOn),
    ("IG_PRO_FLASHMLA_SCHEDULE", "shared", AlwaysOn),
    ("IG_PRO_FULL_DENSE_CACHE", "1", AlwaysOn),
    ("IG_PRO_FUSED_PACKED_WQKV", "1", AlwaysOn),
    ("IG_PRO_INDEX_LANES_PARALLEL", "1", AlwaysOn),
    // About 157 MB per GPU; the long-context tiers may need it off.
    ("IG_PRO_JOURNAL_RESIDENT", "1", Sched("journal_resident")),
    // The previous weight layout switch kernels and drains (same bytes, slower); off uses the
    // faster switch.
    ("IG_PRO_LAYOUT_SWITCH_LEGACY", "1", Feature("layout_switch_legacy")),
    ("IG_PRO_MAIN_CPUS", "8,10,12,14,72,74,76,78", Pinning),
    ("IG_PRO_NEXTN", "1", Sched("nextn_mtp")),
    // The workers' prefix-cache trees; the serving
    // process's batcher reads it too.
    ("IG_PRO_PREFIX_CACHE", "1", Feature("prefix_cache")),
    // The long prefix cache: with a long region, the trees keep long requests' long-region
    // pages too, and the planner matches a retracted request again. Needs prefix_cache.
    ("IG_PRO_LONG_PREFIX_CACHE", "1", Feature("long_prefix_cache")),
    // Whole variable spans: under varlen prefill a variable chunk takes the prompt's
    // remaining rows unpadded instead of a row bucket (the block pads once at its end).
    // Needs varlen_prefill. Off until its GPU comparison passes.
    ("IG_PRO_VARIABLE_WHOLE_SPANS", "1", Feature("variable_whole_spans")),
    // Variable-length prompts' prefill rows per owner and step (128, or 1024: the workers'
    // BF16 workspace and the planner's budget; 1024 by default, see below).
    ("IG_PRO_VARIABLE_PREFILL_ROWS", "{}", Sched("variable_prefill_rows")),
    ("IG_PRO_NEXTN_GRAPH", "1", Sched("nextn_mtp")),
    ("IG_PRO_NEXTN_MTP", "1", Sched("nextn_mtp")),
    ("IG_PRO_PACKED_C4_PREFIX", "1", AlwaysOn),
    // Kernel errors surface at the end of the step; off for debugging.
    ("IG_PRO_PREFILL_ASYNC", "1", Sched("prefill_async")),
    ("IG_PRO_PREFILL_BORROWED_OUTPUT", "1", AlwaysOn),
    ("IG_PRO_PREFILL_STEP_POOL", "1", AlwaysOn),
    ("IG_PRO_PROJECTION_SINGLE_PASS", "1", AlwaysOn),
    // R3 (hardware-limit round), frozen at r3u.
    ("IG_PRO_R3_DECODE_GLOBAL_TOKENS", "1024", Geometry),
    ("IG_PRO_R3_EXPERT_BALANCE", "1", AlwaysOn),
    ("IG_PRO_R3_EXPERT_BALANCE_TRACE", "1", Diagnostic),
    ("IG_PRO_R3_MEGA_ATTN", "1", AlwaysOn),
    ("DS_PRO_R3_PREFILL_NO_DRAIN", "1", AlwaysOn),
    ("IG_PRO_R3_PREFILL_W4A4", "1", AlwaysOn),
    ("IG_PRO_R3_ROPE_WOA", "1", AlwaysOn),
    // E-10b; needs the e7b writer bridge of the packed-attention asset.
    ("IG_PRO_QUERY_SINGLE_PASS", "1", AlwaysOn),
    ("IG_PRO_ROUTER_GATE_SINGLE_PASS", "1", AlwaysOn),
    ("IG_PRO_RESET_RELAXED", "1", AlwaysOn),
    ("IG_PRO_ROUTER_LANES_PARALLEL", "1", AlwaysOn),
    ("IG_PRO_SGL_FP8_QUANT", "1", AlwaysOn),
    ("IG_PRO_SPIN_WAIT", "1", Sched("spin_wait")),
    ("IG_PRO_VERIFY_CORE_META", "1", Sched("verify_graph")),
    ("IG_PRO_VERIFY_DEVICE_STATE", "1", Sched("verify_graph")),
    ("IG_PRO_VERIFY_EARLY_COMMIT", "1", Sched("verify_graph")),
    ("IG_PRO_VERIFY_GRAPH", "1", Sched("verify_graph")),
    // E-21: TP head buffers sized for 512 global rows (32 slots x 8 ranks x 2).
    ("IG_PRO_VERIFY_HEAD_SINGLE_PASS", "1", Sched("verify_graph")),
    ("IG_PRO_VERIFY_HOST_TIMING", "1", Diagnostic),
    // One stderr line per prefix-cache checkpoint attempt and per tombstone-skipped finish.
    ("IG_PRO_PREFIX_CKPT_LOG", "1", Diagnostic),
    ("IG_PRO_VERIFY_MHC64", "1", Sched("verify_graph")),
    ("IG_PRO_VERIFY_REPORT_AFTER_LAUNCH", "1", Sched("verify_graph")),
    ("IG_PRO_VERIFY_SINGLE_PASS", "1", Sched("verify_graph")),
    // On by default (added after the official configuration was frozen):
    // sampled requests verify drafts, and with penalties too (the planner reads both;
    // they act only with the verify graph and NextN on).
    ("IG_PRO_SAMPLED_DRAFTS", "1", Sched("sampled_drafts")),
    ("IG_PRO_PENALTY_DRAFTS", "1", Sched("penalty_drafts")),
    // The eager compressors read and write the decode graph's paged state: +6-12% output on
    // every mixed-load phase, no regression in the paired GSM8K-1000 and codeline4k
    // comparisons, official throughput unchanged (measured on 8x B200).
    ("IG_PRO_PAGED_COMPRESSOR_STATE", "1", Sched("paged_compressor_state")),
    // Variable prefill and verify continuation: under mixed load the frozen settings run
    // prefill and decode together in eager steps of about 1.2 s, at about 1/30 of the output
    // rate of these settings; with them, x11 to x41 output on every mixed-load phase, no
    // regression in the paired GSM8K-1000 and codeline4k comparisons, official throughput
    // unchanged (measured on 8x B200).
    ("IG_PRO_VARIABLE_TAIL_PADDING", "1", Sched("variable_tail_padding")),
    ("IG_PRO_NO_MIXED_STEPS", "1", Sched("no_mixed_steps")),
    // Whole-prompt waves (every ready prompt 8192 tokens at position 0) prefill back to back under
    // no_mixed_steps; a pass count K decodes once after every K prefill passes in a row while
    // decode work waits, so the requests of a wave start and finish spread out (the planner only;
    // needs no_mixed_steps). 8 by default; 0: the planner plans as without it.
    ("IG_PRO_FULL_WAVE_DECODE_EVERY", "{}", Sched("full_wave_decode_every")),
    // The decode passes of each such yield (4 by default); more space the groups of a wave apart
    // by longer than their replacement requests take to reach the planner (the planner only;
    // needs full_wave_decode_every > 0 when not 1).
    ("IG_PRO_FULL_WAVE_DECODE_PASSES", "{}", Sched("full_wave_decode_passes")),
    // Continued chunks wait for the next wave: under no_mixed_steps the second and later chunks
    // of a long prompt no longer take a prefill step of their own between decode steps; they
    // prefill with the next wave of new prompts, or after defer_cap_passes decode passes, and the
    // verify continuation runs past them (the planner only; needs no_mixed_steps). Off by default
    // (no mixed-load gain on 8x B200); the cap reaches the planner either way and is read only on.
    ("IG_PRO_DEFER_CONTINUED_CHUNKS", "1", Feature("defer_continued_chunks")),
    ("IG_PRO_DEFER_CAP_PASSES", "{}", Sched("defer_cap_passes")),
    ("IG_PRO_VARIABLE_PACKED_PREPARE", "1", Sched("variable_packed_prepare")),
    ("IG_PRO_VARIABLE_SPAN_BUCKETS", "1", Sched("variable_span_buckets")),
    ("R2_PRO_VERIFY_CONTINUE_STOP_IDS", "1", Sched("verify_continue_stop_ids")),
    ("R2_PRO_VERIFY_CONTINUE_SAMPLED", "1", Sched("verify_continue_sampled")),
    ("R2_PRO_VERIFY_CONTINUE_HELD", "1", Sched("verify_continue_held")),
    ("R2_PRO_VERIFY_CONTINUE_NEAR_MAX", "1", Sched("verify_continue_near_max")),
    // D3: grammar requests (json_schema, forced tool calls; the mask their only logit edit)
    // decode on two-row spans whose placeholder draft the workers always reject, and take part
    // in the verify continuation; each continued step's masks ride its receipt. Needs
    // verify_continue. On by default: schema10 +17.0% and soak +9.7% output in the mixed-load
    // comparison (the other phases not worse), every structured-output and tool-call API case
    // passing, the numerics unchanged (one masked token a step, as before; 8x B200).
    ("R2_PRO_VERIFY_CONTINUE_GRAMMAR", "1", Sched("verify_continue_grammar")),
    // H5: varlen prefill's query head norm + RoPE through SGLang's fused kernel (the one the decode
    // graphs and the full prefill already run: F32 statistics, the normalized row cast to BF16
    // before the RoPE) instead of the checkpoint-BF16 query norm and the BF16 RoPE. Changes the
    // varlen prefill numerics; needs varlen_prefill. On by default: +1.2% to +3.7% output on every
    // mixed-load phase (soak +3.7%), time to first token down, no regression in the paired
    // GSM8K-1000 and codeline4k comparisons (8x B200).
    ("IG_PRO_VARLEN_FUSED_QUERY", "1", Sched("varlen_fused_query")),
    // H7: at an admission step the oldest waiting requests over every owner fill the
    // admitting owners' vacant slots, longest prompt first to the owner with the fewest
    // unprefilled rows, instead of staying on the owner they arrived at (the planner only;
    // the owner a request arrived at stays its label for the counts). Needs prefix_cache =
    // false (a cached prefix is its owner's). On by default (with H6): +7.8% to +9.5% output on the interactive mixed-load phases and +14.8% on
    // the soak, time to first token down, every API case passing (8x B200).
    ("R2_PRO_LATE_BINDING", "1", Sched("late_binding")),
    // SGLang's shortest-prefill-first policy (off by default; needs prefix_cache = true, as in
    // SGLang): waiting requests are admitted, and residents' prefill planned, in order of the
    // prompt rows past their matched prefix, the oldest started prefill keeping one chunk a pass.
    ("IG_PRO_SHORTEST_PREFILL_FIRST", "1", Feature("shortest_prefill_first")),
    // SGLang's aging of that order (`--shortest-prefill-aging-factor`): each prompt row an owner
    // prefills while a request waits lowers its place by this many rows, so shorter prompts pass
    // it over for a bounded time. 0 (the default, SGLang's): no aging; read only with
    // shortest_prefill_first.
    ("IG_PRO_SHORTEST_PREFILL_AGING_FACTOR", "{}", Sched("shortest_prefill_aging_factor")),
    // With that aging: the prompt rows an owner prefills after a request arrives before its aging
    // starts. 0 (the default, as SGLang): at once; above 0 only with a factor above 0.
    ("IG_PRO_SHORTEST_PREFILL_AGING_GRACE_TOKENS", "{}", Sched("shortest_prefill_aging_grace_tokens")),
    // Chunk sharing (the planner only, with the prefix cache): shorter prompts that do not fit a
    // prefill pass whole take chunks beside a started longer one instead of waiting until it
    // ends, and a release of the prefill delayer waits for a pass that can use it. On by default;
    // it delays the first token of prompts with much uncached work.
    ("IG_PRO_PREFILL_CHUNK_SHARING", "1", Feature("prefill_chunk_sharing")),
    // The starvation lane of shortest prefill first (the planner only): a request that has waited
    // this many seconds and fits is admitted ahead of the order and takes at most this share of
    // its rank's prompt rows ahead of the others. Off by default (0 s).
    ("IG_PRO_STARVATION_LANE_WAIT_S", "{}", Feature("starvation_lane_wait_s")),
    ("IG_PRO_STARVATION_LANE_SHARE", "{}", Feature("starvation_lane_share")),
    // Long context: the long region's book pages per owner (the planner admits requests past the
    // short context against it, the workers allocate it; 0 keeps the short context only), the
    // decode passes between two long prefill chunks (0: no limit) and, with the long prefill
    // blocks, the decode passes after each long chunk instead. `launch_plan` resolves "auto" to a
    // number before the switches are made (`resolve_long_pool`).
    ("IG_PRO_LONG_POOL_PAGES", "{}", Sched("long_pool_pages")),
    ("R2_PRO_LONG_PREFILL_INTERVAL", "{}", Sched("long_prefill_interval")),
    ("IG_PRO_LONG_BLOCK_WAIT", "{}", Sched("long_block_wait")),
    // H6: the workers' device block cache rounds a scope's blocks up to eight classes per power
    // of two (at most 12.5% over the request), so steps of other row counts reuse cached blocks
    // instead of a cudaMalloc each. On by default (with H7, the same mixed-load comparison).
    ("IG_POOL_SIZE_CLASSES", "1", Sched("pool_size_classes")),
    // H6: every eager slot step (varlen prefill, mixed, tails) runs inside one block-cache scope,
    // as the M8192 full prefill does, so its embedding and last residual recycle instead of a
    // cudaMalloc / cudaFree (a device drain) each. On by default (with H7, the same comparison).
    ("IG_PRO_SLOT_STEP_POOL", "1", Sched("slot_step_pool")),
    // H6's allocation trace: per process, every driver allocation, free and memory query by
    // call stack (diagnostic; its value is the output directory).
    ("IG_POOL_ALLOC_TRACE", "1", Diagnostic),
    // A finishing request no longer breaks the verify continuation: +3.6% to +12.5% output
    // on the mixed-load phases the continuation reaches, no regression in the paired
    // GSM8K-1000 and codeline4k comparisons, official throughput unchanged (8x B200).
    ("IG_PRO_EPISODE_FREE_DECODE", "1", Sched("episode_free_decode")),
    // Varlen prefill: a rank's prefill requests of one step run as one packed block, the
    // way SGLang runs an extend batch, and its compressor projections and MoE gate run once
    // over the block's rows: +19.5% to +31.1% output on every mixed-load phase, time to first
    // token level with SGLang, no regression in the paired GSM8K-1000 and codeline4k
    // comparisons, official throughput unchanged (it takes the full prefill path; 8x B200).
    ("IG_PRO_VARLEN_PREFILL", "1", Sched("varlen_prefill")),
    ("IG_PRO_PACKED_ROWS_LINEAR", "1", Sched("packed_rows_linear")),
    // D5a, unpadded tails: a variable prompt is cut where the padded tails cut it (so a prefix hit
    // on a cut computes exactly as the cold prompt does), without the padding rows: +6.4% to +9.5%
    // output on the four interactive mixed-load phases (soak +1.4%, not significant), time to first
    // token down on each, the prefix-cache checks bit-identical to the padded tails, no
    // regression in the paired GSM8K-1000 and codeline4k comparisons, official throughput
    // unchanged (it takes the full prefill path; 8x B200). Needs varlen_prefill and
    // variable_tail_padding, and not variable_whole_spans.
    ("IG_PRO_VARIABLE_UNPADDED_TAILS", "1", Sched("variable_unpadded_tails")),
    // Resident varlen step metadata and the C4 layers' device selection: a varlen step's layer
    // metadata (cache writer rows, gather ids, sparse indices, fused C4 K plan) stays on the
    // device, each part uploading only its used bytes when it changes, and the C4 layers select
    // and plan on the device (paged score + TopK into a device buffer, SGLang's sparse prefill
    // index combine, no host read-back): a 1024-row prefill step about 23 ms shorter, +7.7%
    // output on the soak phase and time to first token down on every mixed-load phase, prefill
    // unchanged bit for bit, no difference in the paired GSM8K-1000 and codeline4k comparisons,
    // official throughput unchanged (8x B200). c4_device_plan needs varlen_resident_meta and the
    // varlen-c4 kernel group.
    ("IG_PRO_VARLEN_RESIDENT_META", "1", Sched("varlen_resident_meta")),
    ("IG_PRO_C4_DEVICE_PLAN", "1", Sched("c4_device_plan")),
    // Three host-side changes that leave every result unchanged bit for bit (the same kernels on
    // the same inputs; only host waits, stream placement or allocation time change). The per-row
    // draws of a sampling pass run on 16 side streams in parallel instead of one after another
    // on the pass's stream; the drains left inside a queued varlen layer (routing flag read,
    // MegaMoE boundary, multi-span row join) follow the layer drain rule, with the routing flag
    // checked once before the step's results are read; a wide epoch builds every slot's packed
    // attention state when it starts instead of on the slot's first prepare. On by default:
    // +4.6% soak and +1.8% official output, every other mixed-load phase +1.8% to +4.7%, soak
    // latency p90 lower for every request kind, greedy outputs at concurrency 1 identical and the
    // fan-out's shadow checks without a mismatch (a 4-vs-4 comparison together with the held
    // prefill delay, which stays off; 8x B200).
    ("IG_PRO_SAMPLING_FANOUT", "1", Sched("sampling_fanout")),
    ("IG_PRO_VARLEN_LAYER_NO_SYNC", "1", Sched("varlen_layer_no_sync")),
    ("IG_PRO_PREBUILD_SLOTS", "1", Sched("prebuild_slots")),
    // After a sampling replay, the spans the graph's sampling stage leaves alone (grammar spans)
    // draw from the stage's FP32 head logits instead of projecting the same rows a second time
    // (two AllGathers, the head GEMM and a drain fewer; no new kernel). On by default: shadow
    // checks comparing the two logits byte for byte found no row that differs, the steady decode
    // cycle 0.38-0.44 ms shorter, soak output +0.8%, every other mixed-load phase, official
    // output and soak latency p90 within bounds (a 4-vs-4 comparison against the defaults above;
    // 8x B200).
    ("IG_PRO_BONUS_FROM_GRAPH", "1", Sched("bonus_from_graph")),
    ("PRO_NATIVE_C4_INDEX_ASSETS", "paged-f32", AlwaysOn),
    ("PRO_NATIVE_WOA_FP8_BUILD", "1", AlwaysOn),
    ("PRO_R1_NATIVE_B32_ATTENTION_FINISH", "batched", Geometry),
    ("PRO_R1_NATIVE_B32_ATTENTION_PREPARE", "batched", Geometry),
    ("PRO_R1_NATIVE_B32_LIVE_C256", "1", Geometry),
    ("PRO_R1_NATIVE_B32_LIVE_OVERLAP", "1", Sched("decode_overlap")),
    ("PRO_R1_NATIVE_B32_PADDED_LIVE", "1", Geometry),
    ("PRO_R1_NATIVE_C16_BUILD_PACKED", "1", AlwaysOn),
    ("PRO_R1_NATIVE_EXPERT_MODE", "{}", Sched("expert_mode")),
    ("PRO_R1_NATIVE_EXPERT_SLOT_LIMIT", "{}", Sched("slots_per_owner")),
    ("PRO_R1_NATIVE_EXPERT_TP_BF16_HEAD", "1", AlwaysOn),
    ("PRO_R1_NATIVE_HTTP_PREFILL_ROWS", "{}", Sched("full_prefill_rows")),
    ("PRO_R1_NATIVE_HTTP_PROMPT_TOKENS", "8192", Removed),
    ("PRO_R1_NATIVE_LIVE_RESOURCE_EVIDENCE", "1", Diagnostic),
    ("PRO_R1_NATIVE_MEGAMOE_ALLOW_COMPILE", "1", Removed),
    ("PRO_R1_NATIVE_MEGAMOE_LEASE_S", "2400", Removed),
    ("R2_D5_STEP_TRACE", "1", Diagnostic),
    ("R2_D5_TOKEN_LOG", "1", Diagnostic),
    ("R2_PRO_ASYNC_PUBLISH", "1", AlwaysOn),
    // Receipt-only commits: each worker commits its own completion of a fused step. Only the
    // MTP verify episode takes them; the B32 live episode of --disable-speculative-decoding
    // commits from all eight completions, so the switch follows the verify graph.
    ("R2_PRO_COMMIT_RECEIPT_ONLY", "1", Sched("verify_graph")),
    ("R2_PRO_EPISODE_RETIRE", "1", Sched("episode_retire")),
    ("R2_PRO_FUSED_STEP", "1", AlwaysOn),
    ("R2_PRO_IDLE_DELAY_MS", "{}", Sched("idle_delay_ms")),
    ("R2_PRO_PLANNER_IN_PROCESS", "1", AlwaysOn),
    ("R2_PRO_PREFILL_CHAIN", "1", ServeProcess("prefill_chain")),
    ("R2_PRO_SERVE_CPU", "16", ServeProcess("serve_cpu")),
    ("R2_PRO_SPIN_WAIT", "1", Sched("spin_wait")),
    ("R2_PRO_VERIFY_CONTINUE", "1", Sched("verify_continue")),
];

/// Host topology for the pinning rule: the NUMA node of each GPU in CUDA
/// device order (PCI bus order) and the first physical CPU of each node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Topology {
    pub gpu_nodes: Vec<u32>,
    pub node_first_cpu: Vec<u32>,
}

impl Topology {
    /// Read the topology from sysfs: NVIDIA PCI functions in bus order and
    /// the node cpulists. `None` on hosts without that information (pinning
    /// is then left off).
    pub fn probe() -> Option<Self> {
        let mut gpus: Vec<(String, u32)> = std::fs::read_dir("/sys/bus/pci/drivers/nvidia")
            .ok()?
            .filter_map(|e| {
                let name = e.ok()?.file_name().into_string().ok()?;
                if !name.contains(':') {
                    return None;
                }
                let node = std::fs::read_to_string(format!("/sys/bus/pci/drivers/nvidia/{name}/numa_node")).ok()?;
                let node: i64 = node.trim().parse().ok()?;
                Some((name, u32::try_from(node.max(0)).ok()?))
            })
            .collect();
        gpus.sort();
        let max_node = gpus.iter().map(|g| g.1).max()?;
        let mut node_first_cpu = Vec::new();
        for node in 0..=max_node {
            let list = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/cpulist")).ok()?;
            node_first_cpu.push(first_cpu(&list)?);
        }
        Some(Self { gpu_nodes: gpus.into_iter().map(|g| g.1).collect(), node_first_cpu })
    }
}

/// First CPU of a cpulist such as `0-63,128-191`.
fn first_cpu(list: &str) -> Option<u32> {
    list.trim().split([',', '-']).next()?.parse().ok()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pinning {
    /// Worker main-thread CPU per rank.
    pub main_cpus: Vec<u32>,
    /// The serving process's scheduler thread.
    pub serve_cpu: u32,
}

/// The pinning rule of the official run: each worker's main thread goes to its
/// GPU's NUMA node, skipping the node's first 8 cores and taking every
/// second physical core (GPUs 0-3 -> 8, 10, 12, 14 and GPUs 4-7 -> 72, 74,
/// 76, 78 on a 2 x 64-core host); the serving scheduler thread takes core 16
/// of GPU 0's node, past the workers there. Hyperthread siblings are not
/// reserved (measured: no gain).
pub fn derive_pinning(topology: &Topology) -> Result<Pinning, String> {
    let mut used_on = vec![0u32; topology.node_first_cpu.len()];
    let mut main_cpus = Vec::with_capacity(topology.gpu_nodes.len());
    for (rank, &node) in topology.gpu_nodes.iter().enumerate() {
        let first = *topology.node_first_cpu.get(node as usize).ok_or_else(|| format!("GPU {rank} on unknown node {node}"))?;
        let slot = &mut used_on[node as usize];
        main_cpus.push(first + 8 + 2 * *slot);
        *slot += 1;
    }
    let node0 = *topology.gpu_nodes.first().ok_or("no GPU")? as usize;
    let serve_cpu = (topology.node_first_cpu[node0] + 16).max(topology.node_first_cpu[node0] + 8 + 2 * used_on[node0]);
    Ok(Pinning { main_cpus, serve_cpu })
}

fn scalar(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn key<'a>(sched: &'a ConfigTable, key: &str, name: &str) -> Result<&'a serde_json::Value, String> {
    sched.get(key).ok_or_else(|| format!("scheduler key {key} missing (needed by {name})"))
}

/// The pinning a resolved scheduler table asks for: `main_cpus` /
/// `serve_cpu` are `"auto"` (derived from `topology`; none without one),
/// `"off"`, or explicit values (`"8,10,..."`, one CPU per rank / a CPU).
pub fn pinning(sched: &ConfigTable, topology: Option<&Topology>) -> Result<(Option<String>, Option<String>), String> {
    let derived = topology.map(derive_pinning).transpose()?;
    let main = match scalar(key(sched, "main_cpus", "IG_PRO_MAIN_CPUS")?).as_str() {
        "off" => None,
        "auto" => derived.as_ref().map(|p| p.main_cpus.iter().map(u32::to_string).collect::<Vec<_>>().join(",")),
        list => Some(list.to_string()),
    };
    let serve = match scalar(key(sched, "serve_cpu", "R2_PRO_SERVE_CPU")?).as_str() {
        "off" => None,
        "auto" => derived.as_ref().map(|p| p.serve_cpu.to_string()),
        cpu => Some(cpu.to_string()),
    };
    Ok((main, serve))
}

/// Which automatic rule [`resolve_variable_cuts`] applied to the variable prefill cuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoCuts {
    /// None: the cut keys stay as the defaults or the user's table set them.
    Set,
    /// Q2.6 16.77, D5: whole variable spans of up to 1024 rows.
    WholeSpans,
    /// Q2.6 16.80: whole variable spans of up to 2048 rows.
    Rows2048,
}

/// The variable prefill cuts in effect. Both rules apply only with the prefix cache off, the
/// varlen block on and `variable_prefill_rows` at 1024; with `prefix_cache = true` D5a's cuts stay,
/// so a hit on a cut computes exactly as the cold prompt does.
///
/// Q2.6 16.77: with `whole_spans_without_prefix_cache` (default on) and both cut keys at their
/// defaults (`variable_whole_spans = false`, `variable_unpadded_tails = true`, D5a's cuts), the table
/// gets whole spans instead (D5: `variable_whole_spans = true`, `variable_unpadded_tails = false`).
/// Without the cache no prefix hit needs D5a's cut positions, and every cut costs a prefill step.
/// Any other value of a cut key is the user's and stays.
///
/// Q2.6 16.80: with `variable_rows_2048_without_prefix_cache` (default off) and the cuts at their
/// defaults or whole spans, an owner's step takes up to 2048 rows of whole spans
/// (`variable_prefill_rows = 2048`, `variable_whole_spans = true`, `variable_unpadded_tails = false`,
/// `variable_span_buckets = false`): about half the prefill steps of the soak phase.
///
/// `validate`, `launch_plan` and `derived_config` all call it, so the workers, the checks and
/// `--print-config` see the same cuts.
pub fn resolve_variable_cuts(sched: &mut ConfigTable) -> AutoCuts {
    let flag = |key: &str| sched.get(key).and_then(serde_json::Value::as_bool);
    let eligible = flag("prefix_cache") != Some(true)
        && flag("varlen_prefill") == Some(true)
        && sched.get("variable_prefill_rows").map(scalar).as_deref() == Some("1024");
    let cuts = (flag("variable_whole_spans"), flag("variable_unpadded_tails"));
    let d5a = cuts == (Some(false), Some(true));
    let whole = cuts == (Some(true), Some(false));
    let rule = if eligible && flag("variable_rows_2048_without_prefix_cache") == Some(true) && (d5a || whole) {
        sched.insert("variable_prefill_rows".into(), 2048.into());
        sched.insert("variable_span_buckets".into(), false.into());
        AutoCuts::Rows2048
    } else if eligible && flag("whole_spans_without_prefix_cache") == Some(true) && d5a {
        AutoCuts::WholeSpans
    } else {
        return AutoCuts::Set;
    };
    sched.insert("variable_whole_spans".into(), true.into());
    sched.insert("variable_unpadded_tails".into(), false.into());
    rule
}

/// `Backend::derived_config` for the cuts: the cut keys in effect, `_source` "auto" when
/// [`resolve_variable_cuts`] switched them, else "set" (the defaults or the user's table).
pub fn derived_cuts(sched: &ConfigTable) -> ConfigTable {
    let mut merged = crate::profile::sched_defaults();
    merged.extend(sched.clone());
    let rule = resolve_variable_cuts(&mut merged);
    let basis = match rule {
        AutoCuts::Rows2048 => "variable_rows_2048_without_prefix_cache with prefix_cache = false: \
                               whole variable spans of up to 2048 rows",
        AutoCuts::WholeSpans => "whole_spans_without_prefix_cache with prefix_cache = false: whole variable spans (D5)",
        AutoCuts::Set if merged.get("prefix_cache").and_then(serde_json::Value::as_bool) == Some(true) =>
            "prefix_cache = true: the cuts as set (D5a by default, so a prefix hit computes exactly)",
        AutoCuts::Set => "as set",
    };
    let mut out = ConfigTable::new();
    for key in ["variable_whole_spans", "variable_unpadded_tails", "variable_prefill_rows", "variable_span_buckets"] {
        let switched = match rule {
            AutoCuts::Set => false,
            AutoCuts::WholeSpans => key == "variable_whole_spans" || key == "variable_unpadded_tails",
            AutoCuts::Rows2048 => true,
        };
        out.insert(key.into(), merged.get(key).cloned().unwrap_or(serde_json::Value::Null));
        out.insert(format!("{key}_source"), (if switched { "auto" } else { "set" }).into());
        out.insert(format!("{key}_basis"), basis.into());
    }
    out
}

/// Late binding with the prefix cache: late binding moves waiting requests to other owners at
/// admission, while each request's prefix-cache record stays on the owner it arrived at, so with
/// `prefix_cache = true` the table gets `late_binding = false`, whatever it said. Returns whether
/// it switched the key. `validate`, `launch_plan` and `derived_config` all call it, as they call
/// [`resolve_variable_cuts`], so the workers, the checks and `--print-config` agree.
pub fn resolve_late_binding(sched: &mut ConfigTable) -> bool {
    let on = |key: &str| sched.get(key).and_then(serde_json::Value::as_bool) == Some(true);
    if !(on("prefix_cache") && on("late_binding")) {
        return false;
    }
    sched.insert("late_binding".into(), false.into());
    true
}

/// Shortest prefill first without the prefix cache: it orders waiting requests by their rows past
/// the matched prefix, as SGLang's cache-aware policy of that name, so with the prefix cache off
/// the table gets `shortest_prefill_first = false`, whatever it said. The merged table does not
/// say whether `true` was written or is the default (on), so `true` without the prefix cache is
/// not refused. Returns whether it switched the key. `validate`, `launch_plan` and
/// `derived_config` all call it, as they call [`resolve_late_binding`]. `prefill_chunk_sharing`,
/// which acts with the prefix cache only, goes off with it in the same way.
pub fn resolve_shortest_prefill_first(sched: &mut ConfigTable) -> bool {
    let on = |sched: &ConfigTable, key: &str| sched.get(key).and_then(serde_json::Value::as_bool) == Some(true);
    if on(sched, "prefix_cache") {
        return false;
    }
    if on(sched, "prefill_chunk_sharing") {
        sched.insert("prefill_chunk_sharing".into(), false.into());
    }
    if !on(sched, "shortest_prefill_first") {
        return false;
    }
    sched.insert("shortest_prefill_first".into(), false.into());
    true
}

/// `Backend::derived_config` for shortest prefill first: the value in effect, `_source` "auto"
/// when [`resolve_shortest_prefill_first`] turned it off, else "set" (the defaults or the user's
/// table), and why; and `prefill_chunk_sharing` in effect.
pub fn derived_shortest_prefill_first(sched: &ConfigTable) -> ConfigTable {
    let mut merged = crate::profile::sched_defaults();
    merged.extend(sched.clone());
    let switched = resolve_shortest_prefill_first(&mut merged);
    let basis = if switched {
        "prefix_cache = false: shortest prefill first orders waiting requests by their rows past \
         the matched prefix"
    } else {
        "as set"
    };
    let value = merged.get("shortest_prefill_first").cloned().unwrap_or(serde_json::Value::Null);
    let mut out = ConfigTable::new();
    out.insert("shortest_prefill_first".into(), value);
    out.insert("shortest_prefill_first_source".into(), (if switched { "auto" } else { "set" }).into());
    out.insert("shortest_prefill_first_basis".into(), basis.into());
    out.insert("prefill_chunk_sharing".into(), merged.get("prefill_chunk_sharing").cloned().unwrap_or(serde_json::Value::Null));
    out
}

/// `Backend::derived_config` for late binding: the value in effect, `_source` "auto" when
/// [`resolve_late_binding`] turned it off, else "set" (the defaults or the user's table), and why.
pub fn derived_late_binding(sched: &ConfigTable) -> ConfigTable {
    let mut merged = crate::profile::sched_defaults();
    merged.extend(sched.clone());
    let switched = resolve_late_binding(&mut merged);
    let basis = if switched {
        "prefix_cache = true: late binding moves waiting requests to other owners, \
         and a request's prefix-cache record stays on the owner it arrived at"
    } else {
        "as set"
    };
    let mut out = ConfigTable::new();
    out.insert("late_binding".into(), merged.get("late_binding").cloned().unwrap_or(serde_json::Value::Null));
    out.insert("late_binding_source".into(), (if switched { "auto" } else { "set" }).into());
    out.insert("late_binding_basis".into(), basis.into());
    out
}

/// The continuation of sampled requests without their drafts: `verify_continue_sampled` continues
/// steps whose sampled requests verify drafts, so with `sampled_drafts = false` it has nothing to
/// act on, and the planner refuses it (`enable_verify_continue_sampled`). The table gets
/// `verify_continue_sampled = false` then, whatever it said, as [`resolve_late_binding`] does: the
/// merged table does not say whether `true` was written or is the default. Returns whether it
/// switched the key. `validate`, `launch_plan` and `derived_config` all call it.
pub fn resolve_sampled_continuation(sched: &mut ConfigTable) -> bool {
    let is = |key: &str, value: bool| sched.get(key).and_then(serde_json::Value::as_bool) == Some(value);
    if !(is("sampled_drafts", false) && is("verify_continue_sampled", true)) {
        return false;
    }
    sched.insert("verify_continue_sampled".into(), false.into());
    true
}

/// `Backend::derived_config` for the continuation of sampled requests: the value in effect,
/// `_source` "auto" when [`resolve_sampled_continuation`] turned it off, else "set" (the defaults
/// or the user's table), and why.
pub fn derived_sampled_continuation(sched: &ConfigTable) -> ConfigTable {
    let mut merged = crate::profile::sched_defaults();
    merged.extend(sched.clone());
    let switched = resolve_sampled_continuation(&mut merged);
    let basis = if switched {
        "sampled_drafts = false: the verify continuation of sampled requests needs their drafts"
    } else {
        "as set"
    };
    let mut out = ConfigTable::new();
    out.insert("verify_continue_sampled".into(), merged.get("verify_continue_sampled").cloned().unwrap_or(serde_json::Value::Null));
    out.insert("verify_continue_sampled_source".into(), (if switched { "auto" } else { "set" }).into());
    out.insert("verify_continue_sampled_basis".into(), basis.into());
    out
}

/// The whole-prompt wave keys a table leaves alone (8 and 4 by default): `full_wave_decode_every`
/// becomes 0 when the table sets `no_mixed_steps = false` (the rule needs no_mixed_steps), and
/// `full_wave_decode_passes` becomes 1 when `every` is then 0 (more passes need a pass count).
/// `long_prefill_interval` (16) becomes 0 with `no_mixed_steps = false` in the same way: it spaces
/// the long prefill steps that no_mixed_steps keeps apart from decode steps.
/// Left alone means out of the table or at the default: the front end hands over the merged table,
/// in which a key nobody wrote stands at its default. So `no_mixed_steps = false` or
/// `full_wave_decode_every = 0` starts by itself; only another value the table sets can conflict.
/// Returns why it filled a key, if it did. `validate`, `launch_plan` and `derived_config` all call
/// it, so the workers, the checks and `--print-config` agree.
pub fn fill_full_wave_keys(user: &mut ConfigTable) -> Option<&'static str> {
    let mut why = None;
    let defaults = crate::profile::sched_defaults();
    let left_alone = |user: &ConfigTable, key: &str| user.get(key).is_none_or(|value| defaults.get(key) == Some(value));
    if left_alone(user, "full_wave_decode_every")
        && user.get("no_mixed_steps").and_then(serde_json::Value::as_bool) == Some(false)
    {
        user.insert("full_wave_decode_every".into(), 0.into());
        why = Some("no_mixed_steps = false: whole-prompt waves decode in groups only under no_mixed_steps");
    }
    if left_alone(user, "long_prefill_interval")
        && user.get("no_mixed_steps").and_then(serde_json::Value::as_bool) == Some(false)
    {
        user.insert("long_prefill_interval".into(), 0.into());
        why = why.or(Some("no_mixed_steps = false: a long prefill chunk rides the mixed steps, with no interval"));
    }
    if left_alone(user, "full_wave_decode_passes")
        && user.get("full_wave_decode_every").and_then(serde_json::Value::as_u64) == Some(0)
    {
        user.insert("full_wave_decode_passes".into(), 1.into());
        why = why.or(Some("full_wave_decode_every = 0: one decode pass, as without the rule"));
    }
    why
}

/// `Backend::derived_config` for the whole-prompt wave keys: the values in effect, `_source`
/// "auto" when [`fill_full_wave_keys`] filled one, else "set" (the defaults or the user's table),
/// and why.
pub fn derived_full_wave(sched: &ConfigTable) -> ConfigTable {
    let mut user = sched.clone();
    let filled = fill_full_wave_keys(&mut user);
    let mut merged = crate::profile::sched_defaults();
    merged.extend(user);
    let mut out = ConfigTable::new();
    for key in ["full_wave_decode_every", "full_wave_decode_passes", "long_prefill_interval"] {
        out.insert(key.into(), merged.get(key).cloned().unwrap_or(serde_json::Value::Null));
    }
    out.insert("full_wave_decode_source".into(), (if filled.is_some() { "auto" } else { "set" }).into());
    out.insert("full_wave_decode_basis".into(), filled.unwrap_or("as set").into());
    out
}

/// The long prefix cache before the long region is known: `long_prefix_cache` (on by default) acts
/// on the prefix cache's trees (the host tier takes them, long-region pages included). The table
/// gets `long_prefix_cache = false` with the prefix cache off. Returns why it switched the key off,
/// if it did. [`resolve_long_context`] calls it, then turns the key off without a long region;
/// `validate` (which does not know `--max-model-len`) calls it alone.
pub fn resolve_long_prefix_cache(sched: &mut ConfigTable) -> Option<&'static str> {
    let on = |key: &str| sched.get(key).and_then(serde_json::Value::as_bool) == Some(true);
    if !on("long_prefix_cache") {
        return None;
    }
    if on("prefix_cache") {
        return None;
    }
    sched.insert("long_prefix_cache".into(), false.into());
    Some("prefix_cache = false: the long prefix cache acts on the prefix cache's trees")
}

/// `Backend::derived_config` for the long prefix cache: the value in effect, `_source` "auto" when
/// [`resolve_long_context`] turned it off, else "set", and why.
pub fn derived_long_prefix_cache(sched: &ConfigTable, max_model_len: u32) -> ConfigTable {
    let mut merged = crate::profile::sched_defaults();
    merged.extend(sched.clone());
    let mut out = ConfigTable::new();
    let (switched, basis) = match resolve_long_context(&mut merged, max_model_len) {
        Ok((_, _, Some(reason))) => (true, reason.to_string()),
        Ok(_) if merged.get("long_prefix_cache").and_then(serde_json::Value::as_bool) == Some(true) => {
            (false, "on with the prefix cache and a long region".into())
        }
        Ok(_) => (false, "as set".into()),
        Err(error) => (false, error),
    };
    out.insert("long_prefix_cache".into(), merged.get("long_prefix_cache").cloned().unwrap_or(serde_json::Value::Null));
    out.insert("long_prefix_cache_source".into(), (if switched { "auto" } else { "set" }).into());
    out.insert("long_prefix_cache_basis".into(), basis.into());
    out
}

/// The long region `long_pool_pages = "auto"` gives with the long prefix cache in effect at the full
/// context (`--max-model-len` of `profile::MAX_MODEL_LEN`): the trees keep finished requests'
/// long-region pages there too, so the fewest pages, which run one full-context request alone, would
/// leave them nothing. 9,068 book pages an owner (12.08 GiB a GPU) is the region the C256 agent
/// comparison ran with. A shorter context keeps the fewest pages: its region was never measured
/// with more, and a small region under memory pressure retracts long requests early, as before.
pub const LONG_POOL_PAGES_WITH_LONG_PREFIX_CACHE: u64 = 9_068;

/// Whether `long_pool_pages = "auto"` takes [`LONG_POOL_PAGES_WITH_LONG_PREFIX_CACHE`] for this
/// table (as [`resolve_long_prefix_cache`] left it): the prefix cache and the long prefix cache on,
/// at the full context.
fn long_pool_floor(sched: &ConfigTable, max_model_len: u32) -> bool {
    let on = |key: &str| sched.get(key).and_then(serde_json::Value::as_bool) == Some(true);
    max_model_len >= crate::profile::MAX_MODEL_LEN && on("prefix_cache") && on("long_prefix_cache")
}

/// A `long_pool_pages` page count: a number, or the same digits as a string. `--config` keeps a
/// key's type, and the default here is the string "auto", so a page count there is written
/// `long_pool_pages = "12000"`.
fn long_pool_count(value: &serde_json::Value) -> Option<u64> {
    match value {
        serde_json::Value::String(text) if !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) => {
            text.parse().ok()
        }
        _ => value.as_u64(),
    }
}

/// Long context: the long region's book pages per owner for a deployment of `max_model_len`.
/// `long_pool_pages = "auto"` gives the fewest pages that admit a request of `max_model_len`
/// positions (`ig_engine::pro_geometry::long_pool_min_pages`, the planner's own admission rule;
/// 0 within the short context), and at the full context with the long prefix cache in effect (the
/// table as [`resolve_long_prefix_cache`] left it) at least [`LONG_POOL_PAGES_WITH_LONG_PREFIX_CACHE`]; a
/// number is the user's and must be at least the pages needed, or a request the deployment accepts
/// would be refused by the planner. The table gets the number; returns it and whether it was
/// derived. `launch_plan` and `derived_config` call it.
pub fn resolve_long_pool(sched: &mut ConfigTable, max_model_len: u32) -> Result<(u64, bool), String> {
    let needed = ig_engine::pro_geometry::long_pool_min_pages(max_model_len as usize) as u64;
    let auto_pages = if long_pool_floor(sched, max_model_len) {
        needed.max(LONG_POOL_PAGES_WITH_LONG_PREFIX_CACHE)
    } else {
        needed
    };
    let (pages, auto) = match sched.get("long_pool_pages") {
        Some(serde_json::Value::String(text)) if text == "auto" => (auto_pages, true),
        Some(value) => match long_pool_count(value) {
            Some(pages) => (pages, false),
            None => return Err(format!("scheduler key long_pool_pages = {value}: expected \"auto\" or a page count")),
        },
        None => (auto_pages, true),
    };
    if pages < needed {
        return Err(format!(
            "--max-model-len {max_model_len} needs scheduler key long_pool_pages >= {needed} \
             (or \"auto\"), got {pages}"));
    }
    sched.insert("long_pool_pages".into(), pages.into());
    Ok((pages, auto))
}

/// The long context of one launch, in the order the rules depend on each other:
/// [`resolve_long_prefix_cache`] (the prefix cache), then [`resolve_long_pool`]
/// (whose "auto" floor needs the long prefix cache in effect), then `long_prefix_cache = false`
/// when that leaves no long region (0 pages: the workers keep the short context only, and the
/// switch would act on nothing). Returns the pages, whether they were derived, and why the long
/// prefix cache was turned off, if it was. `launch_plan`, `derived_config` and
/// `cache_tiers_in_effect` call it.
pub fn resolve_long_context(sched: &mut ConfigTable, max_model_len: u32)
    -> Result<(u64, bool, Option<&'static str>), String>
{
    let switched = resolve_long_prefix_cache(sched);
    let (pages, auto) = resolve_long_pool(sched, max_model_len)?;
    let on = sched.get("long_prefix_cache").and_then(serde_json::Value::as_bool) == Some(true);
    if pages == 0 && on {
        sched.insert("long_prefix_cache".into(), false.into());
        return Ok((pages, auto, Some("no long region: --max-model-len within the short context")));
    }
    Ok((pages, auto, switched))
}

/// `Backend::derived_config` for the long region: the pages in effect, `_source` "auto" when
/// [`resolve_long_pool`] derived them, else "set", and the basis (with the device bytes per GPU).
pub fn derived_long_pool(sched: &ConfigTable, max_model_len: u32) -> ConfigTable {
    let mut merged = crate::profile::sched_defaults();
    merged.extend(sched.clone());
    let mut out = ConfigTable::new();
    match resolve_long_context(&mut merged, max_model_len) {
        Ok((pages, auto, _)) => {
            let bytes = pages * ig_engine::pro_geometry::LONG_POOL_PAGE_BYTES as u64;
            let how = match (auto, long_pool_floor(&merged, max_model_len)) {
                (true, true) => "with the long prefix cache at the full context, at least \
                                 LONG_POOL_PAGES_WITH_LONG_PREFIX_CACHE",
                (true, false) => "the fewest pages",
                (false, _) => "as set, at least the pages needed",
            };
            out.insert("long_pool_pages".into(), pages.into());
            out.insert("long_pool_pages_source".into(), (if auto { "auto" } else { "set" }).into());
            out.insert("long_pool_pages_basis".into(), format!(
                "{how} for --max-model-len {max_model_len} (requests past {OFFICIAL_MAX_CONTEXT} positions \
                 use the long region); {bytes} device bytes per GPU").into());
        }
        Err(error) => {
            out.insert("long_pool_pages".into(), serde_json::Value::Null);
            out.insert("long_pool_pages_source".into(), "invalid".into());
            out.insert("long_pool_pages_basis".into(), error.into());
        }
    }
    out
}

/// `Backend::validate_config`: the merged table (overlaid on the profile
/// defaults) must yield the worker switches, and the pinning keys must be
/// `"auto"`, `"off"`, one CPU per rank (`main_cpus`) or one CPU (`serve_cpu`).
/// The cuts are checked as [`resolve_variable_cuts`] leaves them, as the workers get them.
pub fn validate(sched: &ConfigTable) -> Result<(), String> {
    let mut user = sched.clone();
    fill_full_wave_keys(&mut user);
    let mut merged = crate::profile::sched_defaults();
    merged.extend(user);
    resolve_variable_cuts(&mut merged);
    resolve_late_binding(&mut merged);
    resolve_sampled_continuation(&mut merged);
    resolve_shortest_prefill_first(&mut merged);
    resolve_long_prefix_cache(&mut merged);
    worker_env(&merged, None)?;
    let cpus = |key: &str, count: usize| -> Result<(), String> {
        let value = scalar(&merged[key]);
        if value == "auto" || value == "off" {
            return Ok(());
        }
        let parsed: Result<Vec<u32>, _> = value.split(',').map(|c| c.trim().parse::<u32>()).collect();
        match parsed {
            Ok(list) if list.len() == count => Ok(()),
            _ => Err(format!("scheduler key {key} = {value:?}: expected \"auto\", \"off\" or {count} CPU number(s)")),
        }
    };
    let rows = scalar(&merged["variable_prefill_rows"]);
    if rows != "128" && rows != "1024" && rows != "2048" {
        return Err(format!("scheduler key variable_prefill_rows = {rows}: expected 128, 1024 or 2048"));
    }
    // D5a's prerequisites, refused here with the keys rather than at the planner's start-up
    // under its environment names. On by default, so the message says how to change the other key.
    let on = |key: &str| merged.get(key).and_then(serde_json::Value::as_bool) == Some(true);
    // Soak ledger (Q2.6 16.76): 2048 variable rows run whole spans through the varlen block only.
    // Off by default (1024 rows), so the message says how to keep the other key.
    if rows == "2048" {
        for (needed, value) in [("varlen_prefill", true), ("variable_whole_spans", true),
                                ("variable_unpadded_tails", false), ("variable_span_buckets", false)] {
            if on(needed) != value {
                return Err(format!("scheduler key variable_prefill_rows = 2048 needs {needed} = {value} \
                                    (set variable_prefill_rows = 1024 to keep {needed} = {})", !value));
            }
        }
    }
    if on("variable_unpadded_tails") {
        for (needed, value) in [("varlen_prefill", true), ("variable_tail_padding", true), ("variable_whole_spans", false)] {
            if on(needed) != value {
                return Err(format!("scheduler key variable_unpadded_tails = true needs {needed} = {value} \
                                    (set variable_unpadded_tails = false to set {needed} = {})", !value));
            }
        }
        if rows != "1024" {
            return Err(format!("scheduler key variable_unpadded_tails = true needs variable_prefill_rows = 1024, \
                                not {rows} (set variable_unpadded_tails = false for {rows} rows)"));
        }
    }
    // The workers' and the planner's own rules for two more pairs, likewise refused with the keys.
    if on("varlen_prefill") && !on("paged_compressor_state") {
        return Err("scheduler key varlen_prefill = true needs paged_compressor_state = true \
                    (set varlen_prefill = false to set paged_compressor_state = false)".into());
    }
    if on("variable_span_buckets") && !on("variable_packed_prepare") {
        return Err("scheduler key variable_span_buckets = true needs variable_packed_prepare = true \
                    (set variable_span_buckets = false to set variable_packed_prepare = false)".into());
    }
    // D3's prerequisite (on by default): the grammar continuation rides the verify continuation.
    if on("verify_continue_grammar") {
        for needed in ["verify_continue", "nextn_mtp", "verify_graph"] {
            if !on(needed) {
                return Err(format!("scheduler key verify_continue_grammar = true needs {needed} = true \
                                    (set verify_continue_grammar = false to set {needed} = false)"));
            }
        }
    }
    // B4's prerequisites, likewise (both on by default): the C4 device selection needs the resident
    // metadata and varlen prefill, the resident metadata needs varlen prefill (the workers would
    // otherwise refuse at start-up under their environment names, or drop it silently).
    if on("c4_device_plan") {
        for needed in ["varlen_resident_meta", "varlen_prefill"] {
            if !on(needed) {
                return Err(format!("scheduler key c4_device_plan = true needs {needed} = true \
                                    (set c4_device_plan = false to set {needed} = false)"));
            }
        }
    }
    if on("varlen_resident_meta") && !on("varlen_prefill") {
        return Err("scheduler key varlen_resident_meta = true needs varlen_prefill = true \
                    (set varlen_resident_meta = false and c4_device_plan = false to set varlen_prefill = false)".into());
    }
    // H5's prerequisite, likewise (on by default): the fused query is a varlen prefill operator.
    if on("varlen_fused_query") && !on("varlen_prefill") {
        return Err("scheduler key varlen_fused_query = true needs varlen_prefill = true \
                    (set varlen_fused_query = false to set varlen_prefill = false)".into());
    }
    // Shortest prefill first's aging (0 by default: none): a finite factor of at least 0, above 0
    // only where shortest prefill first is in effect (with the prefix cache).
    let aging = &merged["shortest_prefill_aging_factor"];
    match aging.as_f64() {
        Some(factor) if factor.is_finite() && factor >= 0.0 => {
            if factor > 0.0 && !on("shortest_prefill_first") {
                return Err(format!("scheduler key shortest_prefill_aging_factor = {aging} needs shortest prefill first \
                                    (prefix_cache = true, shortest_prefill_first not false)"));
            }
        }
        _ => return Err(format!("scheduler key shortest_prefill_aging_factor = {aging}: expected a number of at least 0")),
    }
    // Its grace (0 by default: none): a whole number of prompt rows, above 0 only with a factor
    // above 0.
    let grace = &merged["shortest_prefill_aging_grace_tokens"];
    match grace.as_u64() {
        Some(rows) => {
            if rows > 0 && !aging.as_f64().is_some_and(|factor| factor > 0.0) {
                return Err(format!("scheduler key shortest_prefill_aging_grace_tokens = {grace} needs \
                                    shortest_prefill_aging_factor above 0"));
            }
        }
        None => return Err(format!("scheduler key shortest_prefill_aging_grace_tokens = {grace}: \
                                    expected a whole number of at least 0")),
    }
    // Whole-prompt waves decoding every K passes (8 by default; 0: off): a planner rule of no_mixed_steps.
    let every = &merged["full_wave_decode_every"];
    match every.as_u64() {
        Some(0) => {}
        Some(1..=1000) if !on("no_mixed_steps") => {
            return Err(format!("scheduler key full_wave_decode_every = {every} needs no_mixed_steps = true \
                                (set full_wave_decode_every = 0 to set no_mixed_steps = false)"));
        }
        Some(1..=1000) => {}
        _ => return Err(format!("scheduler key full_wave_decode_every = {every}: expected a pass count from 0 to 1000 (0: off)")),
    }
    // Decode passes per yield of such a wave (4 by default; 1 with K = 0).
    let passes = &merged["full_wave_decode_passes"];
    match passes.as_u64() {
        Some(1) => {}
        Some(2..=64) if every.as_u64() == Some(0) => {
            return Err(format!("scheduler key full_wave_decode_passes = {passes} needs full_wave_decode_every > 0 \
                                (set full_wave_decode_passes = 1 to set full_wave_decode_every = 0)"));
        }
        Some(2..=64) => {}
        _ => return Err(format!("scheduler key full_wave_decode_passes = {passes}: expected a pass count from 1 to 64 (1: one)")),
    }
    // Deferred continued chunks (off by default): a planner rule of no_mixed_steps, with a pass cap.
    if on("defer_continued_chunks") && !on("no_mixed_steps") {
        return Err("scheduler key defer_continued_chunks = true needs no_mixed_steps = true \
                    (set defer_continued_chunks = false to set no_mixed_steps = false)".into());
    }
    let cap = &merged["defer_cap_passes"];
    if !cap.as_u64().is_some_and(|passes| (1..=1000).contains(&passes)) {
        return Err(format!("scheduler key defer_cap_passes = {cap}: expected a pass count from 1 to 1000"));
    }
    // The long prefix cache acts on the prefix cache's trees: without the prefix cache it is off
    // (`resolve_long_prefix_cache`, above), whatever the table says.
    // Long context: the region's pages are checked against --max-model-len in `launch_plan`.
    let pages = &merged["long_pool_pages"];
    if pages.as_str() != Some("auto") && long_pool_count(pages).is_none() {
        return Err(format!("scheduler key long_pool_pages = {pages}: expected \"auto\" or a page count"));
    }
    let interval = &merged["long_prefill_interval"];
    if interval.as_u64().is_none() {
        return Err(format!("scheduler key long_prefill_interval = {interval}: expected a pass count (0: no limit)"));
    }
    if interval.as_u64() != Some(0) && !on("no_mixed_steps") {
        return Err(format!("scheduler key long_prefill_interval = {interval} needs no_mixed_steps = true \
                            (set long_prefill_interval = 0 to set no_mixed_steps = false)"));
    }
    let (wait, share) = (&merged["starvation_lane_wait_s"], &merged["starvation_lane_share"]);
    let (Some(seconds), Some(of)) = (wait.as_f64(), share.as_f64()) else {
        return Err(format!("scheduler keys starvation_lane_wait_s = {wait}, starvation_lane_share = {share}: expected numbers"));
    };
    let lane = ig_engine::pro_starvation_lane::StarvationLane::new(seconds, of)
        .map_err(|error| format!("scheduler keys starvation_lane_wait_s = {wait}, starvation_lane_share = {share}: {error}"))?;
    if lane.is_some() && !on("shortest_prefill_first") {
        return Err("scheduler key starvation_lane_wait_s > 0 needs shortest_prefill_first = true and prefix_cache = true".into());
    }
    let sharing = &merged["prefill_chunk_sharing"];
    if !sharing.is_boolean() {
        return Err(format!("scheduler key prefill_chunk_sharing = {sharing}: expected true or false"));
    }
    if lane.is_some() && !on("prefill_chunk_sharing") {
        return Err("scheduler key starvation_lane_wait_s > 0 needs prefill_chunk_sharing = true".into());
    }
    let wait = &merged["long_block_wait"];
    if !wait.as_u64().is_some_and(|passes| passes >= 1) {
        return Err(format!("scheduler key long_block_wait = {wait}: expected a pass count of at least 1"));
    }
    // Which top-k libraries the launch spec names (`launch::with_long_assets`); no worker switch.
    let exact = &merged["long_exact_topk"];
    if !exact.is_boolean() {
        return Err(format!("scheduler key long_exact_topk = {exact}: expected a boolean"));
    }
    cpus("main_cpus", crate::backend::OWNERS)?;
    cpus("serve_cpu", 1)
}

/// The workers' switch variables for one resolved scheduler table. Boolean
/// keys that are false leave their variables unset; a missing key is an
/// error (the table is the profile defaults overlaid by the user's values,
/// so every key is present).
pub fn worker_env(sched: &ConfigTable, topology: Option<&Topology>) -> Result<Vec<(&'static str, String)>, String> {
    let geometry = key(sched, "slots_per_owner", "geometry")?.as_u64() == Some(OFFICIAL_SLOTS_PER_OWNER)
        && key(sched, "max_context", "geometry")?.as_u64() == Some(OFFICIAL_MAX_CONTEXT);
    let (main_cpus, serve_cpu) = pinning(sched, topology)?;
    let mut env = Vec::new();
    // With the starvation lane off its share says nothing, so neither variable is set.
    let lane_off = key(sched, "starvation_lane_wait_s", "IG_PRO_STARVATION_LANE_WAIT_S")?.as_f64() == Some(0.0);
    for &(name, value, disposition) in RECIPE_SWITCHES {
        if lane_off && matches!(disposition, Feature("starvation_lane_wait_s" | "starvation_lane_share")) {
            continue;
        }
        match disposition {
            AlwaysOn => env.push((name, value.to_string())),
            Geometry if geometry => env.push((name, value.to_string())),
            Pinning => env.extend(main_cpus.clone().map(|cpus| (name, cpus))),
            Sched(k) | Feature(k) => match key(sched, k, name)? {
                serde_json::Value::Bool(true) => env.push((name, if value == "{}" { "1".into() } else { value.into() })),
                serde_json::Value::Bool(false) => {}
                other if value == "{}" => env.push((name, scalar(other))),
                other => return Err(format!("scheduler key {k} = {other} for {name}: expected a boolean")),
            },
            // The workers keep their helper threads off the scheduler's CPU too
            // (`cpu_pin::helper_cpus`), as the official run's workers did.
            ServeProcess("serve_cpu") => env.extend(serve_cpu.clone().map(|cpu| (name, cpu))),
            Geometry | ServeProcess(_) | Diagnostic | Removed => {}
        }
    }
    // The long prefix cache (on by default) acts only with the prefix cache and a long region:
    // `resolve_long_context` turns the key off otherwise, and a table that has not been through
    // it (the prefix cache off, or `long_pool_pages` still "auto") carries no switch either.
    let long_region = sched.get("long_pool_pages").and_then(long_pool_count).unwrap_or(0) > 0;
    if !(long_region && sched.get("prefix_cache").and_then(serde_json::Value::as_bool) == Some(true)) {
        env.retain(|(name, _)| *name != "IG_PRO_LONG_PREFIX_CACHE");
    }
    Ok(env)
}

/// The serving process's switch values (installed through
/// `ig_engine::pro_host::settings` before the batcher starts): the worker
/// switches, of which the batcher reads several (`R2_PRO_*`,
/// `IG_PRO_VERIFY_GRAPH`), plus the keys only the serving process reads.
pub fn serve_env(sched: &ConfigTable, topology: Option<&Topology>) -> Result<Vec<(&'static str, String)>, String> {
    let mut env = worker_env(sched, topology)?;
    for &(name, value, disposition) in RECIPE_SWITCHES {
        if let ServeProcess(k) = disposition {
            if k == "serve_cpu" {
                continue;
            }
            match key(sched, k, name)? {
                serde_json::Value::Bool(true) => env.push((name, value.to_string())),
                serde_json::Value::Bool(false) => {}
                other => return Err(format!("scheduler key {k} = {other} for {name}: expected a boolean")),
            }
        }
    }
    Ok(env)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defaults() -> ConfigTable {
        crate::profile::sched_defaults()
    }

    /// D3: on by default (the planner's switch in the defaults' environment); it needs the
    /// verify continuation, and turning a prerequisite off alone is refused with the advice to
    /// turn the grammar continuation off too; off, the switch leaves the environment.
    #[test]
    fn the_grammar_continuation_rides_the_verify_continuation() {
        assert_eq!(defaults()["verify_continue_grammar"], serde_json::Value::Bool(true));
        assert_eq!(validate(&ConfigTable::new()), Ok(()), "the defaults have its prerequisites");
        let has_switch = |table: &ConfigTable| serve_env(table, Some(&b200x8())).unwrap().iter()
            .any(|(name, value)| *name == "R2_PRO_VERIFY_CONTINUE_GRAMMAR" && value == "1");
        assert!(has_switch(&defaults()), "on by default");
        let mut off = defaults();
        off.insert("verify_continue_grammar".into(), false.into());
        assert!(!has_switch(&off));
        for needed in ["verify_continue", "nextn_mtp", "verify_graph"] {
            let mut without = ConfigTable::new();
            without.insert(needed.into(), false.into());
            let refused = validate(&without).unwrap_err();
            assert!(refused.contains(&format!("verify_continue_grammar = true needs {needed} = true"))
                    && refused.contains("set verify_continue_grammar = false"), "{refused}");
        }
        let mut both = ConfigTable::new();
        both.insert("verify_continue".into(), false.into());
        both.insert("verify_continue_grammar".into(), false.into());
        assert_eq!(validate(&both), Ok(()), "the continuation off with the grammar continuation off");
    }

    /// H5: on by default (the workers' switch in the defaults' environment); it needs varlen
    /// prefill, so varlen prefill off is refused until the fused query is off too (after the
    /// unpadded tails and B4, which refuse first); off, the switch leaves the environment.
    #[test]
    fn the_varlen_fused_query_needs_varlen_prefill() {
        assert_eq!(defaults()["varlen_fused_query"], serde_json::Value::Bool(true));
        assert_eq!(validate(&ConfigTable::new()), Ok(()), "the defaults have its prerequisite");
        let has_switch = |table: &ConfigTable| worker_env(table, Some(&b200x8())).unwrap().iter()
            .any(|(name, value)| *name == "IG_PRO_VARLEN_FUSED_QUERY" && value == "1");
        assert!(has_switch(&defaults()), "on by default");
        let mut off = defaults();
        off.insert("varlen_fused_query".into(), false.into());
        assert!(!has_switch(&off));
        let mut without = ConfigTable::new();
        without.extend([("varlen_prefill".into(), false.into()), ("varlen_resident_meta".into(), false.into()),
                        ("c4_device_plan".into(), false.into()), ("variable_unpadded_tails".into(), false.into())]);
        let refused = validate(&without).unwrap_err();
        assert!(refused.contains("varlen_fused_query = true needs varlen_prefill = true")
                && refused.contains("set varlen_fused_query = false"), "{refused}");
        without.insert("varlen_fused_query".into(), false.into());
        assert_eq!(validate(&without), Ok(()), "varlen prefill off with its operators off");
    }

    /// H6: both switches on by default (the workers' variables in the defaults' environment);
    /// off, each leaves it. Neither needs another key.
    #[test]
    fn the_block_cache_switches_reach_the_workers() {
        for (key, name) in [("pool_size_classes", "IG_POOL_SIZE_CLASSES"), ("slot_step_pool", "IG_PRO_SLOT_STEP_POOL")] {
            assert_eq!(defaults()[key], serde_json::Value::Bool(true), "{key}");
            let has = |table: &ConfigTable| worker_env(table, Some(&b200x8())).unwrap().iter()
                .any(|(n, value)| *n == name && value == "1");
            assert!(has(&defaults()), "{name} on by default");
            let mut off = defaults();
            off.insert(key.into(), false.into());
            assert!(!has(&off), "{name} with {key} = false");
            let mut table = ConfigTable::new();
            table.insert(key.into(), false.into());
            assert_eq!(validate(&table), Ok(()), "{key} = false needs nothing else");
        }
        assert!(!worker_env(&defaults(), Some(&b200x8())).unwrap().iter().any(|(n, _)| *n == "IG_POOL_ALLOC_TRACE"));
    }

    /// Late binding: on by default (the planner's switch in the defaults' environment); the
    /// prefix cache on turns it off by itself, set or not, and `--print-config` says so; off, the
    /// switch leaves the environment.
    #[test]
    fn the_prefix_cache_turns_late_binding_off() {
        assert_eq!(defaults()["late_binding"], serde_json::Value::Bool(true));
        assert_eq!(validate(&ConfigTable::new()), Ok(()));
        let has_switch = |table: &ConfigTable| {
            let mut resolved = defaults();
            resolved.extend(table.clone());
            resolve_late_binding(&mut resolved);
            serve_env(&resolved, Some(&b200x8())).unwrap().iter()
                .any(|(name, value)| *name == "R2_PRO_LATE_BINDING" && value == "1")
        };
        assert!(has_switch(&ConfigTable::new()), "on by default");
        let derived = derived_late_binding(&ConfigTable::new());
        assert_eq!((derived["late_binding"].as_bool(), derived["late_binding_source"].as_str()), (Some(true), Some("set")));
        let mut off = ConfigTable::new();
        off.insert("late_binding".into(), false.into());
        assert!(!has_switch(&off));
        // The prefix cache on alone starts: late binding goes off, with the reason.
        let mut cached = ConfigTable::new();
        cached.insert("prefix_cache".into(), true.into());
        assert_eq!(validate(&cached), Ok(()), "the prefix cache on is not refused");
        assert!(!has_switch(&cached), "late binding off with the prefix cache");
        let derived = derived_late_binding(&cached);
        assert_eq!((derived["late_binding"].as_bool(), derived["late_binding_source"].as_str()), (Some(false), Some("auto")));
        assert!(derived["late_binding_basis"].as_str().unwrap().contains("prefix_cache = true"));
        // Set to true next to the prefix cache: the same.
        cached.insert("late_binding".into(), true.into());
        assert_eq!(validate(&cached), Ok(()));
        assert!(!has_switch(&cached));
        assert_eq!(derived_late_binding(&cached)["late_binding_source"], "auto");
        // Set to false next to the prefix cache: nothing to switch.
        cached.insert("late_binding".into(), false.into());
        assert_eq!(derived_late_binding(&cached)["late_binding_source"], "set");
    }

    /// Long context: "auto" gives the fewest long-region pages for --max-model-len (the planner's
    /// own rule: none within the short context, one page just past it, 4059 at 1M where the
    /// reservation stops at the long context); a number at least that large stays, a smaller one is
    /// refused naming both settings; the switches carry the resolved numbers to the workers.
    #[test]
    fn the_long_region_follows_max_model_len() {
        assert_eq!((defaults()["long_pool_pages"].as_str(), defaults()["long_prefill_interval"].as_u64()), (Some("auto"), Some(16)));
        assert_eq!(defaults()["long_block_wait"].as_u64(), Some(ig_engine::pro_schedule::LONG_BLOCK_WAIT as u64));
        let resolved = |table: &ConfigTable, len: u32| {
            let mut merged = defaults();
            merged.extend(table.clone());
            resolve_long_pool(&mut merged, len).map(|(pages, auto)| (pages, auto, merged))
        };
        let auto = ConfigTable::new();
        assert_eq!(resolved(&auto, 9472).unwrap().0, 0);
        assert_eq!(resolved(&auto, 9473).unwrap().0, 1);
        assert_eq!(resolved(&auto, 1 << 20).unwrap().0, 4059);
        assert_eq!(resolved(&auto, 1 << 20).unwrap().0 as usize, ig_engine::pro_geometry::long_pool_min_pages(1 << 20));
        let mut set = ConfigTable::new();
        set.insert("long_pool_pages".into(), 5000.into());
        let (pages, derived, merged) = resolved(&set, 1 << 20).unwrap();
        assert_eq!((pages, derived), (5000, false));
        let env = worker_env(&merged, None).unwrap();
        assert!(env.contains(&("IG_PRO_LONG_POOL_PAGES", "5000".into())), "{env:?}");
        assert!(env.contains(&("R2_PRO_LONG_PREFILL_INTERVAL", "16".into())), "{env:?}");
        assert!(env.contains(&("IG_PRO_LONG_BLOCK_WAIT", "4".into())), "{env:?}");
        // As `--config` passes it: the key keeps the default's type, so the count is a string.
        let mut quoted = ConfigTable::new();
        quoted.insert("long_pool_pages".into(), "12000".into());
        assert!(validate(&quoted).is_ok());
        let (pages, derived, merged) = resolved(&quoted, 1 << 20).unwrap();
        assert_eq!((pages, derived, merged["long_pool_pages"].as_u64()), (12000, false, Some(12000)));
        assert!(worker_env(&merged, None).unwrap().contains(&("IG_PRO_LONG_POOL_PAGES", "12000".into())));
        assert_eq!(derived_long_pool(&quoted, 1 << 20)["long_pool_pages"].as_u64(), Some(12000));
        quoted.insert("long_pool_pages".into(), "4000".into());
        assert!(resolved(&quoted, 1 << 20).unwrap_err().contains("long_pool_pages >= 4059"));
        for bad in ["", "-1", "12k", " 12000"] {
            quoted.insert("long_pool_pages".into(), bad.into());
            assert!(validate(&quoted).unwrap_err().contains("long_pool_pages"), "{bad:?}");
        }
        set.insert("long_pool_pages".into(), 4000.into());
        let refused = resolved(&set, 1 << 20).unwrap_err();
        assert!(refused.contains("--max-model-len 1048576") && refused.contains("long_pool_pages >= 4059"), "{refused}");
        // --print-config: the pages in effect, where they came from, and the device bytes.
        let derived = derived_long_pool(&ConfigTable::new(), 1 << 20);
        assert_eq!((derived["long_pool_pages"].as_u64(), derived["long_pool_pages_source"].as_str()), (Some(4059), Some("auto")));
        assert!(derived["long_pool_pages_basis"].as_str().unwrap()
            .contains(&format!("{} device bytes", 4059 * ig_engine::pro_geometry::LONG_POOL_PAGE_BYTES)));
        assert_eq!(derived_long_pool(&set, 1 << 20)["long_pool_pages_source"], "invalid");
        // validate: the types only (the pages against --max-model-len are the launch's).
        let mut bad = ConfigTable::new();
        bad.insert("long_pool_pages".into(), "many".into());
        assert!(validate(&bad).unwrap_err().contains("long_pool_pages"));
        let mut bad = ConfigTable::new();
        bad.insert("long_prefill_interval".into(), "often".into());
        assert!(validate(&bad).unwrap_err().contains("long_prefill_interval"));
        let mut bad = ConfigTable::new();
        bad.insert("long_block_wait".into(), 0.into());
        assert!(validate(&bad).unwrap_err().contains("long_block_wait"));
    }

    /// The official host: 2 x 64 cores, GPUs 0-3 on node 0, 4-7 on node 1.
    fn b200x8() -> Topology {
        Topology { gpu_nodes: vec![0, 0, 0, 0, 1, 1, 1, 1], node_first_cpu: vec![0, 64] }
    }

    #[test]
    fn defaults_reproduce_every_official_switch_that_is_not_dropped() {
        // As the launch resolves them: without the prefix cache, shortest prefill first and
        // prefill chunk sharing are off.
        let mut official = defaults();
        resolve_shortest_prefill_first(&mut official);
        let env = worker_env(&official, Some(&b200x8())).unwrap();
        for &(name, value, disposition) in RECIPE_SWITCHES {
            let got = env.iter().find(|(n, _)| *n == name).map(|(_, v)| v.as_str());
            match disposition {
                AlwaysOn | Sched(_) | Geometry | Pinning => {
                    assert!(got.is_some(), "{name} not set by the defaults");
                    if value != "{}" {
                        assert_eq!(got, Some(value), "{name}");
                    }
                }
                ServeProcess("serve_cpu") => assert_eq!(got, Some(value), "{name}"),
                ServeProcess(_) | Diagnostic | Removed => assert_eq!(got, None, "{name} must not reach the workers"),
                // Off by default: the official run stays the frozen recipe.
                Feature(_) => assert_eq!(got, None, "{name} is a feature off by default"),
            }
        }
        let get = |n: &str| env.iter().find(|(k, _)| *k == n).unwrap().1.clone();
        // The value-carrying keys reproduce the recipe's values.
        assert_eq!(get("PRO_R1_NATIVE_EXPERT_MODE"), "w4a8");
        assert_eq!(get("PRO_R1_NATIVE_EXPERT_SLOT_LIMIT"), "32");
        assert_eq!(get("PRO_R1_NATIVE_HTTP_PREFILL_ROWS"), "8192");
        assert_eq!(get("R2_PRO_IDLE_DELAY_MS"), "2");
        // The serving half of the prefill chain stays out of the worker env.
        assert!(env.iter().all(|(n, _)| *n != "R2_PRO_PREFILL_CHAIN"));
        assert_eq!(get("IG_PRO_CHAIN_READ_AHEAD"), "1");
        // The serving process gets every recipe switch the workers get, plus its own.
        let serve = serve_env(&defaults(), Some(&b200x8())).unwrap();
        let got = |n: &str| serve.iter().find(|(k, _)| *k == n).map(|(_, v)| v.clone());
        for name in ["R2_PRO_VERIFY_CONTINUE", "R2_PRO_COMMIT_RECEIPT_ONLY", "R2_PRO_ASYNC_PUBLISH", "R2_PRO_FUSED_STEP",
                     "R2_PRO_EPISODE_RETIRE", "R2_PRO_SPIN_WAIT", "R2_PRO_PREFILL_CHAIN", "IG_PRO_VERIFY_GRAPH"] {
            assert_eq!(got(name).as_deref(), Some("1"), "{name}");
        }
        assert_eq!((got("R2_PRO_IDLE_DELAY_MS").as_deref(), got("R2_PRO_SERVE_CPU").as_deref()), (Some("2"), Some("16")));
    }

    #[test]
    fn the_pinning_rule_reproduces_the_official_cpus() {
        let p = derive_pinning(&b200x8()).unwrap();
        assert_eq!(p.main_cpus, vec![8, 10, 12, 14, 72, 74, 76, 78]);
        assert_eq!(p.serve_cpu, 16);
        let (main, serve) = pinning(&defaults(), Some(&b200x8())).unwrap();
        assert_eq!(main.as_deref(), Some("8,10,12,14,72,74,76,78"));
        assert_eq!(serve.as_deref(), Some("16"));
        // No topology: auto pins nothing; explicit values and "off" win.
        assert_eq!(pinning(&defaults(), None).unwrap(), (None, None));
        let mut sched = defaults();
        sched.insert("main_cpus".into(), "1,2,3,4,5,6,7,9".into());
        sched.insert("serve_cpu".into(), "off".into());
        assert_eq!(pinning(&sched, Some(&b200x8())).unwrap(), (Some("1,2,3,4,5,6,7,9".into()), None));
        // More GPUs on one node push the serve CPU past the workers.
        let dense = Topology { gpu_nodes: vec![0; 8], node_first_cpu: vec![0] };
        let p = derive_pinning(&dense).unwrap();
        assert_eq!(p.main_cpus.last(), Some(&22));
        assert_eq!(p.serve_cpu, 24);
        assert_eq!(first_cpu("64-127,192-255\n"), Some(64));
    }

    #[test]
    fn the_probe_reads_this_host_like_the_official_host() {
        // Only meaningful on a host shaped like the official one.
        if let Some(t) = Topology::probe().filter(|t| t.gpu_nodes.len() == 8 && t.node_first_cpu == [0, 64]) {
            assert_eq!(derive_pinning(&t).unwrap().main_cpus, vec![8, 10, 12, 14, 72, 74, 76, 78]);
        }
    }

    #[test]
    fn graph_geometry_switches_follow_the_geometry() {
        let mut sched = defaults();
        sched.insert("max_context".into(), 131072.into());
        let env = worker_env(&sched, None).unwrap();
        for &(name, _, disposition) in RECIPE_SWITCHES {
            if disposition == Geometry {
                assert!(env.iter().all(|(n, _)| *n != name), "{name} set off the official geometry");
            }
        }
        assert!(env.iter().all(|(n, _)| *n != "IG_PRO_MAIN_CPUS"), "no topology, no pinning");
    }

    #[test]
    fn the_prefix_cache_key_turns_on_the_workers_and_the_serving_batcher() {
        let mut sched = defaults();
        sched.insert("prefix_cache".into(), true.into());
        let workers = worker_env(&sched, Some(&b200x8())).unwrap();
        assert!(workers.contains(&("IG_PRO_PREFIX_CACHE", "1".into())));
        let serve = serve_env(&sched, Some(&b200x8())).unwrap();
        assert!(serve.contains(&("IG_PRO_PREFIX_CACHE", "1".into())));
        sched.insert("prefix_cache".into(), "yes".into());
        assert!(worker_env(&sched, Some(&b200x8())).is_err(), "a non-boolean value is refused");
    }

    #[test]
    fn every_switch_is_classified_once_and_sched_keys_exist() {
        let sched = defaults();
        let mut seen = std::collections::BTreeSet::new();
        for &(name, value, disposition) in RECIPE_SWITCHES {
            assert!(seen.insert(name), "{name} listed twice");
            match disposition {
                Sched(k) | ServeProcess(k) | Feature(k) => assert!(sched.contains_key(k), "{name}: {k} is not a scheduler key"),
                _ => assert_ne!(value, "{}", "{name}: only Sched entries take the key's value"),
            }
        }
        assert!(sched.contains_key("main_cpus"));
    }

    #[test]
    fn sampled_and_penalty_drafts_are_on_by_default_and_can_be_turned_off() {
        let on = |sched: &ConfigTable, name: &str| serve_env(sched, None).unwrap().iter().any(|(n, v)| *n == name && v == "1");
        let defaults = defaults();
        assert!(on(&defaults, "IG_PRO_SAMPLED_DRAFTS") && on(&defaults, "IG_PRO_PENALTY_DRAFTS"));
        let mut sched = defaults.clone();
        sched.insert("penalty_drafts".into(), false.into());
        assert!(on(&sched, "IG_PRO_SAMPLED_DRAFTS") && !on(&sched, "IG_PRO_PENALTY_DRAFTS"));
        sched.insert("sampled_drafts".into(), false.into());
        assert!(!on(&sched, "IG_PRO_SAMPLED_DRAFTS"));
    }

    /// `sampled_drafts = false` starts by itself: the continuation that needs those drafts goes off
    /// with it, in the merged table the front end hands over too, and `--print-config` says why.
    #[test]
    fn sampled_drafts_off_takes_their_continuation_with_it() {
        let has = |table: &ConfigTable| {
            let mut merged = defaults();
            merged.extend(table.clone());
            resolve_sampled_continuation(&mut merged);
            serve_env(&merged, None).unwrap().iter().any(|(n, v)| *n == "R2_PRO_VERIFY_CONTINUE_SAMPLED" && v == "1")
        };
        let derived = |table: &ConfigTable| {
            let d = derived_sampled_continuation(table);
            (d["verify_continue_sampled"].as_bool(), d["verify_continue_sampled_source"].as_str().map(str::to_owned))
        };
        assert!(has(&ConfigTable::new()), "on by default");
        assert_eq!(derived(&ConfigTable::new()), (Some(true), Some("set".into())));
        for mut table in [ConfigTable::new(), defaults()] {
            table.insert("sampled_drafts".into(), false.into());
            assert_eq!(validate(&table), Ok(()));
            assert!(!has(&table));
            assert_eq!(derived(&table), (Some(false), Some("auto".into())));
            table.insert("verify_continue_sampled".into(), false.into());
            assert_eq!(derived(&table), (Some(false), Some("set".into())));
        }
        let mut alone = ConfigTable::new();
        alone.insert("verify_continue_sampled".into(), false.into());
        assert_eq!(validate(&alone), Ok(()), "the continuation off with the drafts on");
    }

    /// The merged table (every key at its default but the one written) resolves as the user's own.
    #[test]
    fn the_wave_keys_follow_in_the_merged_table_too() {
        for (key, value) in [("no_mixed_steps", serde_json::Value::from(false)), ("full_wave_decode_every", 0.into())] {
            let mut merged = defaults();
            merged.insert(key.into(), value);
            assert_eq!(validate(&merged), Ok(()), "{key}");
            let derived = derived_full_wave(&merged);
            assert_eq!((derived["full_wave_decode_every"].as_u64(), derived["full_wave_decode_passes"].as_u64(),
                        derived["full_wave_decode_source"].as_str()), (Some(0), Some(1), Some("auto")), "{key}");
        }
    }

    /// The draw fan-out, the queued layers' relaxed drains, the wide slots' prebuild and the
    /// bonus draws from the graph's logits reach the workers by default, and each key turns its
    /// own switch off alone.
    #[test]
    fn host_side_switches_are_on_by_default_and_each_can_be_turned_off() {
        let switches = [
            ("sampling_fanout", "IG_PRO_SAMPLING_FANOUT"),
            ("varlen_layer_no_sync", "IG_PRO_VARLEN_LAYER_NO_SYNC"),
            ("prebuild_slots", "IG_PRO_PREBUILD_SLOTS"),
            ("bonus_from_graph", "IG_PRO_BONUS_FROM_GRAPH"),
        ];
        let on = |sched: &ConfigTable, name: &str| worker_env(sched, None).unwrap().iter().any(|(n, v)| *n == name && v == "1");
        let defaults = defaults();
        assert_eq!(validate(&defaults), Ok(()));
        for (_, name) in switches {
            assert!(on(&defaults, name), "{name} is on by default");
        }
        for (key, name) in switches {
            let mut sched = defaults.clone();
            sched.insert(key.into(), false.into());
            assert_eq!(validate(&sched), Ok(()), "{key} = false alone is valid");
            for (_, other) in switches {
                assert_eq!(on(&sched, other), other != name, "{key} = false: {other}");
            }
        }
    }

    #[test]
    fn disabling_speculative_decoding_drops_the_nextn_and_verify_switches() {
        let mut sched = defaults();
        sched.insert("nextn_mtp".into(), false.into());
        sched.insert("verify_graph".into(), false.into());
        let env = worker_env(&sched, None).unwrap();
        assert!(env.iter().all(|(n, _)| !n.starts_with("IG_PRO_NEXTN") && !n.starts_with("IG_PRO_VERIFY")));
        assert!(env.iter().any(|(n, _)| *n == "PRO_R1_NATIVE_B32_LIVE_OVERLAP"));
        // The B32 live episode commits from all eight completions: no receipt-only commits,
        // in the workers' or the serving process's environment (the serving process strips
        // the completions from a fused step's commit only with the switch).
        let serve = serve_env(&sched, None).unwrap();
        assert!(env.iter().chain(&serve).all(|(n, _)| *n != "R2_PRO_COMMIT_RECEIPT_ONLY"));
        // With speculative decoding on, the environment is the frozen one.
        let on = serve_env(&defaults(), None).unwrap();
        assert!(on.contains(&("R2_PRO_COMMIT_RECEIPT_ONLY", "1".into())));
    }

    #[test]
    fn the_starvation_lane_is_off_by_default_and_needs_shortest_prefill_first() {
        let lane_env = |table: &ConfigTable| {
            let mut merged = defaults();
            merged.extend(table.clone());
            resolve_shortest_prefill_first(&mut merged);
            worker_env(&merged, Some(&b200x8())).unwrap().into_iter()
                .filter(|(n, _)| n.starts_with("IG_PRO_STARVATION_LANE")).collect::<Vec<_>>()
        };
        let mut sched = ConfigTable::new();
        assert!(lane_env(&sched).is_empty());
        // The official method runs without the prefix cache, so without shortest prefill first.
        sched.insert("starvation_lane_wait_s".into(), 40.into());
        assert!(validate(&sched).unwrap_err().contains("needs shortest_prefill_first"));
        sched.insert("prefix_cache".into(), true.into());
        assert_eq!(validate(&sched), Ok(()));
        assert_eq!(lane_env(&sched), [("IG_PRO_STARVATION_LANE_WAIT_S", "40".to_owned()), ("IG_PRO_STARVATION_LANE_SHARE", "0.125".to_owned())]);
        for (name, bad) in [("starvation_lane_share", serde_json::json!(0)), ("starvation_lane_share", serde_json::json!(2)),
                            ("starvation_lane_wait_s", serde_json::json!("soon")), ("starvation_lane_wait_s", serde_json::json!(-1))] {
            let mut sched = sched.clone();
            sched.insert(name.into(), bad.clone());
            assert!(validate(&sched).unwrap_err().contains(name), "{name} {bad}");
        }
        sched.insert("prefill_chunk_sharing".into(), false.into());
        assert!(validate(&sched).unwrap_err().contains("needs prefill_chunk_sharing"));
    }

    #[test]
    fn prefill_chunk_sharing_is_on_by_default_and_a_boolean() {
        let switch = |table: &ConfigTable| {
            let mut merged = defaults();
            merged.extend(table.clone());
            resolve_shortest_prefill_first(&mut merged);
            worker_env(&merged, Some(&b200x8())).unwrap().into_iter()
                .find(|(n, _)| *n == "IG_PRO_PREFILL_CHUNK_SHARING").map(|(_, v)| v)
        };
        let mut sched = ConfigTable::new();
        // Off without the prefix cache, where it does nothing: the official run stays as it was.
        assert_eq!(switch(&sched), None);
        assert_eq!(derived_shortest_prefill_first(&sched)["prefill_chunk_sharing"], serde_json::Value::Bool(false));
        sched.insert("prefix_cache".into(), true.into());
        assert_eq!(switch(&sched).as_deref(), Some("1"));
        assert_eq!(derived_shortest_prefill_first(&sched)["prefill_chunk_sharing"], serde_json::Value::Bool(true));
        sched.insert("prefill_chunk_sharing".into(), false.into());
        assert_eq!(validate(&sched), Ok(()));
        assert_eq!(switch(&sched), None);
        sched.insert("prefill_chunk_sharing".into(), 0.into());
        assert!(validate(&sched).unwrap_err().contains("prefill_chunk_sharing"));
    }

    #[test]
    fn shortest_prefill_first_is_on_by_default_with_the_prefix_cache_only() {
        let on = |table: &ConfigTable| {
            let mut merged = defaults();
            merged.extend(table.clone());
            resolve_shortest_prefill_first(&mut merged);
            worker_env(&merged, Some(&b200x8())).unwrap().iter()
                .any(|(n, v)| *n == "IG_PRO_SHORTEST_PREFILL_FIRST" && v == "1")
        };
        let derived = |table: &ConfigTable| {
            let d = derived_shortest_prefill_first(table);
            (d["shortest_prefill_first"].as_bool(), d["shortest_prefill_first_source"].as_str().map(str::to_owned))
        };
        let auto = Some("auto".to_owned());
        let set = Some("set".to_owned());
        assert_eq!(defaults()["shortest_prefill_first"], serde_json::Value::Bool(true));
        // The defaults (the prefix cache off, as the official method runs): off, and why.
        assert_eq!(validate(&ConfigTable::new()), Ok(()));
        assert!(!on(&ConfigTable::new()));
        assert_eq!(derived(&ConfigTable::new()), (Some(false), auto.clone()));
        assert!(derived_shortest_prefill_first(&ConfigTable::new())["shortest_prefill_first_basis"]
            .as_str().unwrap().contains("prefix_cache = false"));
        // Written true without the prefix cache: not refused, and off.
        let mut sched = ConfigTable::new();
        sched.insert("shortest_prefill_first".into(), true.into());
        assert_eq!(validate(&sched), Ok(()));
        assert!(!on(&sched));
        assert_eq!(derived(&sched), (Some(false), auto));
        // The prefix cache on: on.
        let mut cached = ConfigTable::new();
        cached.insert("prefix_cache".into(), true.into());
        assert_eq!(validate(&cached), Ok(()));
        assert!(on(&cached));
        assert_eq!(derived(&cached), (Some(true), set.clone()));
        // Turned off next to it: off, as set.
        cached.insert("shortest_prefill_first".into(), false.into());
        assert!(!on(&cached));
        assert_eq!(derived(&cached), (Some(false), set));
    }

    #[test]
    fn the_aging_factor_is_a_number_of_at_least_0_and_above_0_needs_shortest_prefill_first() {
        let factor = |table: &ConfigTable| {
            let mut merged = defaults();
            merged.extend(table.clone());
            resolve_shortest_prefill_first(&mut merged);
            worker_env(&merged, Some(&b200x8())).unwrap().iter()
                .find(|(n, _)| *n == "IG_PRO_SHORTEST_PREFILL_AGING_FACTOR").map(|(_, v)| v.clone())
        };
        let with = |pairs: &[(&str, serde_json::Value)]| -> ConfigTable {
            pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
        };
        // 0 by default (no aging), with or without the prefix cache.
        assert_eq!(defaults()["shortest_prefill_aging_factor"].as_f64(), Some(0.0));
        assert_eq!(factor(&ConfigTable::new()).as_deref(), Some("0.0"));
        assert_eq!(validate(&with(&[("prefix_cache", true.into())])), Ok(()));
        // A factor with the prefix cache, as a float or an integer.
        let aged = with(&[("prefix_cache", true.into()), ("shortest_prefill_aging_factor", 0.1.into())]);
        assert_eq!(validate(&aged), Ok(()));
        assert_eq!(factor(&aged).as_deref(), Some("0.1"));
        assert_eq!(validate(&with(&[("prefix_cache", true.into()), ("shortest_prefill_aging_factor", 1.into())])), Ok(()));
        // Refused: a factor where shortest prefill first is not in effect, below 0, not a number.
        for table in [with(&[("shortest_prefill_aging_factor", 0.1.into())]),
                      with(&[("prefix_cache", true.into()), ("shortest_prefill_first", false.into()),
                             ("shortest_prefill_aging_factor", 0.1.into())]),
                      with(&[("prefix_cache", true.into()), ("shortest_prefill_aging_factor", (-0.1).into())]),
                      with(&[("prefix_cache", true.into()), ("shortest_prefill_aging_factor", "0.1".into())])] {
            assert!(validate(&table).unwrap_err().contains("shortest_prefill_aging_factor"), "{table:?}");
        }
        // Its grace: 0 by default; above 0 with a factor above 0, as a whole number of rows.
        let grace = |table: &ConfigTable| {
            let mut merged = defaults();
            merged.extend(table.clone());
            resolve_shortest_prefill_first(&mut merged);
            worker_env(&merged, Some(&b200x8())).unwrap().iter()
                .find(|(n, _)| *n == "IG_PRO_SHORTEST_PREFILL_AGING_GRACE_TOKENS").map(|(_, v)| v.clone())
        };
        assert_eq!(defaults()["shortest_prefill_aging_grace_tokens"].as_u64(), Some(0));
        assert_eq!(grace(&ConfigTable::new()).as_deref(), Some("0"));
        let graced = with(&[("prefix_cache", true.into()), ("shortest_prefill_aging_factor", 1.into()),
                            ("shortest_prefill_aging_grace_tokens", 100_000.into())]);
        assert_eq!(validate(&graced), Ok(()));
        assert_eq!(grace(&graced).as_deref(), Some("100000"));
        for table in [with(&[("prefix_cache", true.into()), ("shortest_prefill_aging_grace_tokens", 100_000.into())]),
                      with(&[("prefix_cache", true.into()), ("shortest_prefill_aging_factor", 1.into()),
                             ("shortest_prefill_aging_grace_tokens", (-1).into())]),
                      with(&[("prefix_cache", true.into()), ("shortest_prefill_aging_factor", 1.into()),
                             ("shortest_prefill_aging_grace_tokens", 1.5.into())])] {
            assert!(validate(&table).unwrap_err().contains("shortest_prefill_aging_grace_tokens"), "{table:?}");
        }
    }

    #[test]
    fn validate_config_accepts_the_defaults_and_rejects_bad_values() {
        assert_eq!(validate(&ConfigTable::new()), Ok(()));
        let mut sched = ConfigTable::new();
        sched.insert("main_cpus".into(), "1,2,3".into());
        assert!(validate(&sched).unwrap_err().contains("main_cpus"));
        let mut sched = ConfigTable::new();
        sched.insert("serve_cpu".into(), 17.into());
        assert_eq!(validate(&sched), Ok(()));
        sched.insert("decode_overlap".into(), "fast".into());
        assert!(validate(&sched).unwrap_err().contains("expected a boolean"));
    }

    /// Q2.6 16.77, with the 2048-row rule (16.80, on by default) off.
    #[test]
    fn the_cuts_are_whole_spans_with_the_prefix_cache_off_and_d5a_with_it_on() {
        let rows_1024 = || {
            let mut sched = ConfigTable::new();
            sched.insert("variable_rows_2048_without_prefix_cache".into(), false.into());
            sched
        };
        let resolved = |pairs: &[(&str, serde_json::Value)]| {
            let mut sched = defaults();
            sched.extend(rows_1024());
            for (key, value) in pairs {
                sched.insert((*key).into(), value.clone());
            }
            let rule = resolve_variable_cuts(&mut sched);
            (rule == AutoCuts::WholeSpans, sched["variable_whole_spans"].as_bool(), sched["variable_unpadded_tails"].as_bool())
        };
        // The defaults (prefix cache off): whole spans.
        assert_eq!(resolved(&[]), (true, Some(true), Some(false)));
        // The prefix cache on keeps D5a's cuts (a hit on a cut computes exactly as the cold prompt).
        assert_eq!(resolved(&[("prefix_cache", true.into()), ("late_binding", false.into())]),
                   (false, Some(false), Some(true)));
        // Turned off, or a cut key set by the user, or no varlen block / not 1024 rows: as set.
        assert_eq!(resolved(&[("whole_spans_without_prefix_cache", false.into())]), (false, Some(false), Some(true)));
        assert_eq!(resolved(&[("variable_unpadded_tails", false.into())]), (false, Some(false), Some(false)));
        assert_eq!(resolved(&[("variable_whole_spans", true.into()), ("variable_unpadded_tails", false.into())]),
                   (false, Some(true), Some(false)));
        assert_eq!(resolved(&[("varlen_prefill", false.into())]), (false, Some(false), Some(true)));
        assert_eq!(resolved(&[("variable_prefill_rows", 128.into())]), (false, Some(false), Some(true)));
        // The workers get whole spans and no unpadded tails from the resolved defaults.
        let mut sched = defaults();
        sched.extend(rows_1024());
        resolve_variable_cuts(&mut sched);
        let env = worker_env(&sched, None).unwrap();
        assert!(env.iter().any(|(n, _)| *n == "IG_PRO_VARIABLE_WHOLE_SPANS"));
        assert!(!env.iter().any(|(n, _)| *n == "IG_PRO_VARIABLE_UNPADDED_TAILS"));
        // --print-config's "derived": the cuts in effect and why.
        let derived = derived_cuts(&rows_1024());
        assert_eq!((derived["variable_whole_spans"].as_bool(), derived["variable_unpadded_tails"].as_bool()),
                   (Some(true), Some(false)));
        assert_eq!(derived["variable_whole_spans_source"], "auto");
        let mut cached = ConfigTable::new();
        cached.insert("prefix_cache".into(), true.into());
        cached.insert("late_binding".into(), false.into());
        let derived = derived_cuts(&cached);
        assert_eq!((derived["variable_whole_spans"].as_bool(), derived["variable_unpadded_tails_source"].as_str()),
                   (Some(false), Some("set")));
        assert!(derived["variable_whole_spans_basis"].as_str().unwrap().contains("prefix_cache = true"));
    }

    #[test]
    fn unpadded_tails_are_on_by_default_and_need_varlen_the_tail_padding_and_1024_rows() {
        let with = |pairs: &[(&str, serde_json::Value)]| {
            let mut sched = ConfigTable::new();
            for (key, value) in pairs {
                sched.insert((*key).into(), value.clone());
            }
            validate(&sched)
        };
        assert_eq!(with(&[]), Ok(()), "the defaults have every prerequisite");
        assert!(worker_env(&defaults(), None).unwrap().iter().any(|(n, _)| *n == "IG_PRO_VARIABLE_UNPADDED_TAILS"),
                "on by default");
        // Changing a prerequisite alone is refused, saying to turn the unpadded tails off too.
        let cases: [(&str, serde_json::Value, &str); 4] = [
            ("varlen_prefill", false.into(), "varlen_prefill = true"),
            ("variable_tail_padding", false.into(), "variable_tail_padding = true"),
            ("variable_whole_spans", true.into(), "variable_whole_spans = false"),
            ("variable_prefill_rows", 128.into(), "variable_prefill_rows = 1024"),
        ];
        // With the prefix cache off the defaults resolve to whole spans of up to 2048 rows (16.77,
        // 16.80): D5a's own prerequisites are checked with both rules off.
        let d5a = ("whole_spans_without_prefix_cache", serde_json::Value::from(false));
        let rows_1024 = ("variable_rows_2048_without_prefix_cache", serde_json::Value::from(false));
        assert_eq!(with(&[("variable_tail_padding", false.into())]), Ok(()),
                   "whole spans need no tail padding");
        for (key, value, needs) in cases {
            let refused = with(&[(key, value.clone()), d5a.clone(), rows_1024.clone()]).unwrap_err();
            assert!(refused.contains("variable_unpadded_tails") && refused.contains(needs)
                    && refused.contains("set variable_unpadded_tails = false"), "{key}: {refused}");
            // Varlen prefill off also needs B4 and H5 off (their own prerequisite checks, tested below).
            let mut pairs = vec![(key, value), ("variable_unpadded_tails", false.into())];
            if key == "varlen_prefill" {
                pairs.extend([("c4_device_plan", false.into()), ("varlen_resident_meta", false.into()),
                              ("varlen_fused_query", false.into())]);
            }
            assert_eq!(with(&pairs), Ok(()), "{key} with the tails off");
        }
        let mut off = defaults();
        off.insert("variable_unpadded_tails".into(), false.into());
        assert!(!worker_env(&off, None).unwrap().iter().any(|(n, _)| *n == "IG_PRO_VARIABLE_UNPADDED_TAILS"));
    }

    /// Soak ledger (Q2.6 16.76): 2048 variable rows, off by default (1024, its switch's value
    /// unchanged), pass with whole spans and without the span buckets and the unpadded tails;
    /// each missing key is refused by name with the way back to 1024 rows.
    #[test]
    fn variable_prefill_rows_2048_need_whole_spans_without_buckets_or_unpadded_tails() {
        let with = |pairs: &[(&str, serde_json::Value)]| {
            let mut sched = ConfigTable::new();
            for (key, value) in pairs {
                sched.insert((*key).into(), value.clone());
            }
            validate(&sched)
        };
        let rows_env = |pairs: &[(&str, serde_json::Value)]| {
            let mut sched = defaults();
            for (key, value) in pairs {
                sched.insert((*key).into(), value.clone());
            }
            worker_env(&sched, None).unwrap()
        };
        // The defaults keep 1024 rows and their switches.
        assert_eq!(defaults()["variable_prefill_rows"], serde_json::Value::from(1024));
        let env = rows_env(&[]);
        assert!(env.iter().any(|(n, v)| *n == "IG_PRO_VARIABLE_PREFILL_ROWS" && v == "1024"));
        assert!(!env.iter().any(|(n, _)| *n == "IG_PRO_VARIABLE_WHOLE_SPANS"));
        let big: [(&str, serde_json::Value); 4] = [
            ("variable_prefill_rows", 2048.into()), ("variable_whole_spans", true.into()),
            ("variable_unpadded_tails", false.into()), ("variable_span_buckets", false.into()),
        ];
        assert_eq!(with(&big), Ok(()));
        let env = rows_env(&big);
        assert!(env.iter().any(|(n, v)| *n == "IG_PRO_VARIABLE_PREFILL_ROWS" && v == "2048"));
        assert!(env.iter().any(|(n, v)| *n == "IG_PRO_VARIABLE_WHOLE_SPANS" && v == "1"));
        assert!(env.iter().any(|(n, v)| *n == "IG_PRO_VARLEN_PREFILL" && v == "1"));
        assert!(!env.iter().any(|(n, _)| *n == "IG_PRO_VARIABLE_UNPADDED_TAILS" || *n == "IG_PRO_VARIABLE_SPAN_BUCKETS"));
        // Each key left at its default (or varlen prefill off) is refused with its message.
        for (key, value, needs) in [
            ("variable_whole_spans", serde_json::Value::from(false), "variable_whole_spans = true"),
            ("variable_unpadded_tails", true.into(), "variable_unpadded_tails = false"),
            ("variable_span_buckets", true.into(), "variable_span_buckets = false"),
            ("varlen_prefill", false.into(), "varlen_prefill = true"),
        ] {
            let mut pairs = big.to_vec();
            pairs.retain(|(k, _)| *k != key);
            pairs.push((key, value));
            let refused = with(&pairs).unwrap_err();
            assert!(refused.contains(&format!("variable_prefill_rows = 2048 needs {needs}"))
                    && refused.contains("set variable_prefill_rows = 1024"), "{key}: {refused}");
        }
        // 2048 alone over the defaults: whole spans first.
        let refused = with(&[("variable_prefill_rows", 2048.into())]).unwrap_err();
        assert!(refused.contains("needs variable_whole_spans = true"), "{refused}");
        // Other counts stay refused.
        for rows in [256, 512, 1536, 4096] {
            assert!(with(&[("variable_prefill_rows", rows.into())]).unwrap_err().contains("expected 128, 1024 or 2048"), "{rows}");
        }
    }

    /// Q2.6 16.80: `variable_rows_2048_without_prefix_cache` (on by default) gives whole spans of
    /// up to 2048 rows with the prefix cache off, over D5a's default cuts or whole spans; with the
    /// cache on, or the cuts or rows set otherwise, the table stays as set.
    #[test]
    fn rows_2048_apply_with_the_prefix_cache_off_and_d5a_stays_with_it_on() {
        let table = |pairs: &[(&str, serde_json::Value)]| {
            let mut sched = ConfigTable::new();
            for (key, value) in pairs {
                sched.insert((*key).into(), value.clone());
            }
            sched
        };
        let resolved = |pairs: &[(&str, serde_json::Value)]| {
            let mut sched = defaults();
            sched.extend(table(pairs));
            let rule = resolve_variable_cuts(&mut sched);
            (rule, scalar(&sched["variable_prefill_rows"]), sched["variable_whole_spans"].as_bool(),
             sched["variable_unpadded_tails"].as_bool(), sched["variable_span_buckets"].as_bool())
        };
        let on = ("variable_rows_2048_without_prefix_cache", serde_json::Value::from(true));
        // On by default, cache off: 2048 rows of whole spans, no span buckets, over D5a's cuts or
        // whole spans.
        assert_eq!(defaults()["variable_rows_2048_without_prefix_cache"], serde_json::Value::from(true));
        let big = (AutoCuts::Rows2048, "2048".to_string(), Some(true), Some(false), Some(false));
        assert_eq!(resolved(&[]), big);
        // Off: D5 (whole spans of 1024 rows).
        assert_eq!(resolved(&[(on.0, false.into())]), (AutoCuts::WholeSpans, "1024".into(), Some(true), Some(false), Some(true)));
        assert_eq!(resolved(&[on.clone()]), big);
        assert_eq!(resolved(&[on.clone(), ("whole_spans_without_prefix_cache", false.into())]), big);
        assert_eq!(resolved(&[on.clone(), ("variable_whole_spans", true.into()), ("variable_unpadded_tails", false.into())]), big);
        // Cache on: D5a's cuts and 1024 rows stay.
        assert_eq!(resolved(&[on.clone(), ("prefix_cache", true.into()), ("late_binding", false.into())]),
                   (AutoCuts::Set, "1024".into(), Some(false), Some(true), Some(true)));
        // Padded tails, other rows or no varlen block: not switched to 2048 rows.
        assert_eq!(resolved(&[on.clone(), ("variable_unpadded_tails", false.into())]).0, AutoCuts::Set);
        assert_eq!(resolved(&[on.clone(), ("variable_prefill_rows", 128.into())]).0, AutoCuts::Set);
        assert_eq!(resolved(&[on.clone(), ("varlen_prefill", false.into())]).0, AutoCuts::Set);
        // The resolved table passes the checks and reaches the workers as 2048 rows of whole spans.
        assert_eq!(validate(&table(&[on.clone()])), Ok(()));
        let mut sched = defaults();
        sched.extend(table(&[on.clone()]));
        resolve_variable_cuts(&mut sched);
        let env = worker_env(&sched, None).unwrap();
        assert!(env.iter().any(|(n, v)| *n == "IG_PRO_VARIABLE_PREFILL_ROWS" && v == "2048"));
        assert!(env.iter().any(|(n, v)| *n == "IG_PRO_VARIABLE_WHOLE_SPANS" && v == "1"));
        assert!(!env.iter().any(|(n, _)| *n == "IG_PRO_VARIABLE_UNPADDED_TAILS" || *n == "IG_PRO_VARIABLE_SPAN_BUCKETS"));
        // The cache on with the switch on passes too (D5a, 1024 rows).
        assert_eq!(validate(&table(&[on.clone(), ("prefix_cache", true.into()), ("late_binding", false.into())])), Ok(()));
        // --print-config's "derived": the four keys in effect and why.
        let derived = derived_cuts(&table(&[on.clone()]));
        assert_eq!(scalar(&derived["variable_prefill_rows"]), "2048");
        assert_eq!(derived["variable_span_buckets"].as_bool(), Some(false));
        assert_eq!(derived["variable_prefill_rows_source"], "auto");
        assert!(derived["variable_prefill_rows_basis"].as_str().unwrap().contains("2048 rows"));
        let derived = derived_cuts(&ConfigTable::new());
        assert_eq!(derived["variable_prefill_rows_source"], "auto");
        assert_eq!(derived["variable_whole_spans_source"], "auto");
        let derived = derived_cuts(&table(&[(on.0, false.into())]));
        assert_eq!(derived["variable_prefill_rows_source"], "set");
        assert_eq!(derived["variable_whole_spans_source"], "auto");
    }

    /// Deferred continued chunks: off by default with a cap of 15 passes; set on, the planner's
    /// switch and cap enter the environment. They need no_mixed_steps, and the cap is a pass count
    /// of 1 to 1000; off, the switch stays out of the environment (the cap stays, unread).
    #[test]
    fn continued_chunks_defer_only_when_set_under_no_mixed_steps() {
        assert_eq!(defaults()["defer_continued_chunks"], serde_json::Value::Bool(false));
        assert_eq!(defaults()["defer_cap_passes"], serde_json::Value::from(ig_engine::pro_schedule::DEFAULT_DEFER_CAP_PASSES));
        let env = |table: &ConfigTable| serve_env(table, Some(&b200x8())).unwrap();
        assert!(!env(&defaults()).iter().any(|(n, _)| *n == "IG_PRO_DEFER_CONTINUED_CHUNKS"));
        let mut set_on = defaults();
        set_on.insert("defer_continued_chunks".into(), true.into());
        let on = env(&set_on);
        assert!(on.contains(&("IG_PRO_DEFER_CONTINUED_CHUNKS", "1".into())));
        assert!(on.contains(&("IG_PRO_DEFER_CAP_PASSES", "15".into())));
        let with = |pairs: &[(&str, serde_json::Value)]| validate(&pairs.iter().map(|(k, v)| ((*k).into(), v.clone())).collect());
        assert_eq!(with(&[("no_mixed_steps", false.into())]), Ok(()));
        let refused = with(&[("no_mixed_steps", false.into()), ("defer_continued_chunks", true.into())]).unwrap_err();
        assert!(refused.contains("defer_continued_chunks = true needs no_mixed_steps = true")
                && refused.contains("set defer_continued_chunks = false"), "{refused}");
        assert_eq!(with(&[("no_mixed_steps", false.into()), ("defer_continued_chunks", false.into())]), Ok(()));
        assert_eq!(with(&[("defer_cap_passes", 4.into())]), Ok(()));
        for bad in [serde_json::Value::from(0), 1001.into(), "15".into(), (-1).into()] {
            assert!(with(&[("defer_cap_passes", bad.clone())]).unwrap_err().contains("defer_cap_passes"), "{bad}");
        }
    }

    /// The long prefix cache: on by default, and in effect only with the prefix cache and a long
    /// region (a host tier too); then the long region is at least
    /// `LONG_POOL_PAGES_WITH_LONG_PREFIX_CACHE` pages. The defaults (the prefix cache off: the
    /// official, mix and soak launches) carry no switch and keep the fewest pages; validate takes
    /// the key either way, and `false` turns it off.
    #[test]
    fn the_long_prefix_cache_is_on_by_default_where_it_applies() {
        assert_eq!(defaults()["long_prefix_cache"], serde_json::Value::Bool(true));
        let env = |table: &ConfigTable| serve_env(table, Some(&b200x8())).unwrap();
        let has_switch = |table: &ConfigTable| env(table).iter().any(|(n, _)| *n == "IG_PRO_LONG_PREFIX_CACHE");
        let with = |pairs: &[(&str, serde_json::Value)]| -> ConfigTable {
            let mut table = defaults();
            table.extend(pairs.iter().map(|(k, v)| ((*k).to_string(), v.clone())));
            table
        };
        let cached = || with(&[("prefix_cache", true.into()), ("late_binding", false.into())]);
        // The rule: the prefix cache off turns it off and says why.
        let mut table = defaults();
        assert!(resolve_long_prefix_cache(&mut table).unwrap().contains("prefix_cache = false"));
        assert_eq!(table["long_prefix_cache"], serde_json::Value::Bool(false));
        let mut table = cached();
        assert_eq!(resolve_long_prefix_cache(&mut table), None);
        assert_eq!(table["long_prefix_cache"], serde_json::Value::Bool(true));
        // The defaults at the official context and at 1M: off, no switch, the fewest pages.
        for len in [9472, 1 << 20] {
            let mut table = defaults();
            let (pages, auto, off) = resolve_long_context(&mut table, len).unwrap();
            assert_eq!((pages as usize, auto), (ig_engine::pro_geometry::long_pool_min_pages(len as usize), true), "{len}");
            assert!(off.unwrap().contains("prefix_cache = false"), "{len}");
            assert!(!has_switch(&table), "{len}");
        }
        assert!(!has_switch(&defaults()), "the unresolved defaults carry no switch");
        // The prefix cache at the official context: no long region, so off.
        let mut table = cached();
        let (pages, _, off) = resolve_long_context(&mut table, 9472).unwrap();
        assert_eq!(pages, 0);
        assert!(off.unwrap().contains("no long region"));
        assert!(!has_switch(&table) && !has_switch(&cached()));
        // The prefix cache at 1M: on, with the larger region, and both processes get the switch.
        let mut table = cached();
        assert_eq!(resolve_long_context(&mut table, 1 << 20).unwrap(), (LONG_POOL_PAGES_WITH_LONG_PREFIX_CACHE, true, None));
        assert!(env(&table).contains(&("IG_PRO_LONG_PREFIX_CACHE", "1".into())));
        assert!(env(&table).contains(&("IG_PRO_LONG_POOL_PAGES", "9068".into())));
        assert!(worker_env(&table, Some(&b200x8())).unwrap().contains(&("IG_PRO_LONG_PREFIX_CACHE", "1".into())));
        // `false` by hand: off, the fewest pages.
        let mut table = with(&[("prefix_cache", true.into()), ("late_binding", false.into()), ("long_prefix_cache", false.into())]);
        assert_eq!(resolve_long_context(&mut table, 1 << 20).unwrap(), (4059, true, None));
        assert!(!has_switch(&table));
        // A shorter context keeps the fewest pages, the long prefix cache on (robust.pressure's 32K
        // launch retracts long requests in that small region).
        let mut table = cached();
        let (pages, auto, off) = resolve_long_context(&mut table, 32768, ).unwrap();
        assert_eq!((pages as usize, auto, off), (ig_engine::pro_geometry::long_pool_min_pages(32768), true, None));
        assert!(pages < 100 && has_switch(&table));
        // A page count by hand is kept, at least the pages needed.
        let mut table = with(&[("prefix_cache", true.into()), ("late_binding", false.into()), ("long_pool_pages", "5000".into())]);
        assert_eq!(resolve_long_context(&mut table, 1 << 20).unwrap(), (5000, false, None));
        assert!(has_switch(&table));
        // What --print-config shows.
        let shown = |table: &ConfigTable, len: u32| {
            let mut out = derived_long_prefix_cache(table, len);
            out.extend(derived_long_pool(table, len));
            (out["long_prefix_cache"].clone(), out["long_prefix_cache_source"].clone(), out["long_pool_pages"].clone())
        };
        let user = |pairs: &[(&str, serde_json::Value)]| -> ConfigTable { pairs.iter().map(|(k, v)| ((*k).to_string(), v.clone())).collect() };
        assert_eq!(shown(&ConfigTable::new(), 1 << 20), (false.into(), "auto".into(), 4059u64.into()));
        assert_eq!(shown(&user(&[("prefix_cache", true.into())]), 1 << 20), (true.into(), "set".into(), 9068u64.into()));
        assert_eq!(shown(&user(&[("prefix_cache", true.into())]), 9472), (false.into(), "auto".into(), 0u64.into()));
        assert_eq!(shown(&user(&[("prefix_cache", true.into()), ("long_prefix_cache", false.into())]), 1 << 20),
                   (false.into(), "set".into(), 4059u64.into()));
        // validate takes the key either way (the prefix cache off turns it off, not a refusal).
        let valid = |pairs: &[(&str, serde_json::Value)]| validate(&user(pairs));
        assert_eq!(valid(&[]), Ok(()));
        assert_eq!(valid(&[("long_prefix_cache", true.into())]), Ok(()));
        assert_eq!(valid(&[("long_prefix_cache", false.into())]), Ok(()));
        assert_eq!(valid(&[("long_prefix_cache", true.into()), ("prefix_cache", true.into()), ("late_binding", false.into())]), Ok(()));
    }

    /// Whole-prompt waves decoding every K passes: 8 by default, which the environment carries
    /// as 8; another pass count, 0 (the planner leaves the wave back to back) included, enters it
    /// as set. K > 0 needs no_mixed_steps, and K is a pass count from 0 to 1000; with K = 0 a
    /// table that leaves full_wave_decode_passes out gets 1 ([`fill_full_wave_keys`]).
    #[test]
    fn full_wave_decode_every_is_eight_by_default_and_needs_no_mixed_steps() {
        assert_eq!(defaults()["full_wave_decode_every"], serde_json::Value::from(8));
        let env = |table: &ConfigTable| serve_env(table, Some(&b200x8())).unwrap();
        assert!(env(&defaults()).contains(&("IG_PRO_FULL_WAVE_DECODE_EVERY", "8".into())));
        let mut set = defaults();
        set.insert("full_wave_decode_every".into(), 0.into());
        set.insert("full_wave_decode_passes".into(), 1.into());
        assert!(env(&set).contains(&("IG_PRO_FULL_WAVE_DECODE_EVERY", "0".into())));
        let with = |pairs: &[(&str, serde_json::Value)]| validate(&pairs.iter().map(|(k, v)| ((*k).into(), v.clone())).collect());
        assert_eq!(with(&[]), Ok(()));
        assert_eq!(with(&[("full_wave_decode_every", 0.into()), ("full_wave_decode_passes", 1.into())]), Ok(()));
        assert_eq!(with(&[("full_wave_decode_every", 0.into())]), Ok(()));
        assert_eq!(with(&[("no_mixed_steps", false.into()), ("full_wave_decode_every", 0.into())]), Ok(()));
        let refused = with(&[("no_mixed_steps", false.into()), ("full_wave_decode_every", 6.into())]).unwrap_err();
        assert!(refused.contains("full_wave_decode_every = 6 needs no_mixed_steps = true")
                && refused.contains("set full_wave_decode_every = 0"), "{refused}");
        for bad in [serde_json::Value::from(1001), "8".into(), (-1).into(), true.into()] {
            assert!(with(&[("full_wave_decode_every", bad.clone())]).unwrap_err().contains("full_wave_decode_every"), "{bad}");
        }
    }

    /// Decode passes per yield of a whole-prompt wave: 4 by default, which the environment
    /// carries as 4; another pass count enters it as set. More than 1 needs
    /// full_wave_decode_every > 0, and the count is from 1 to 64.
    #[test]
    fn full_wave_decode_passes_is_four_by_default_and_needs_full_wave_decode_every() {
        assert_eq!(defaults()["full_wave_decode_passes"], serde_json::Value::from(4));
        let env = |table: &ConfigTable| serve_env(table, Some(&b200x8())).unwrap();
        assert!(env(&defaults()).contains(&("IG_PRO_FULL_WAVE_DECODE_PASSES", "4".into())));
        let mut set = defaults();
        set.insert("full_wave_decode_passes".into(), 1.into());
        assert!(env(&set).contains(&("IG_PRO_FULL_WAVE_DECODE_PASSES", "1".into())));
        let with = |pairs: &[(&str, serde_json::Value)]| validate(&pairs.iter().map(|(k, v)| ((*k).into(), v.clone())).collect());
        assert_eq!(with(&[("full_wave_decode_every", 8.into()), ("full_wave_decode_passes", 4.into())]), Ok(()));
        assert_eq!(with(&[("full_wave_decode_every", 0.into()), ("full_wave_decode_passes", 1.into())]), Ok(()));
        let refused = with(&[("full_wave_decode_every", 0.into()), ("full_wave_decode_passes", 3.into())]).unwrap_err();
        assert!(refused.contains("full_wave_decode_passes = 3 needs full_wave_decode_every > 0")
                && refused.contains("set full_wave_decode_passes = 1"), "{refused}");
        // Set by the table itself, with no_mixed_steps = false (which leaves K at 0): refused too.
        let refused = with(&[("no_mixed_steps", false.into()), ("full_wave_decode_passes", 3.into())]).unwrap_err();
        assert!(refused.contains("full_wave_decode_passes = 3 needs full_wave_decode_every > 0"), "{refused}");
        for bad in [serde_json::Value::from(0), 65.into(), "4".into(), (-1).into(), true.into()] {
            let pairs = [("full_wave_decode_every", 8.into()), ("full_wave_decode_passes", bad.clone())];
            assert!(with(&pairs).unwrap_err().contains("full_wave_decode_passes"), "{bad}");
        }
    }

    /// A table written before the whole-prompt wave defaults (8 and 4) with `no_mixed_steps =
    /// false` still validates: K and the passes it leaves out become 0 and 1, the environment
    /// carries those, and `--print-config` shows them as "auto". K set by the table stays its own.
    #[test]
    fn a_table_with_mixed_steps_gets_the_wave_keys_off() {
        let mut user = ConfigTable::new();
        user.insert("no_mixed_steps".into(), false.into());
        assert_eq!(validate(&user), Ok(()));
        let mut filled = user.clone();
        assert!(fill_full_wave_keys(&mut filled).unwrap().contains("no_mixed_steps = false"));
        assert_eq!((filled["full_wave_decode_every"].as_u64(), filled["full_wave_decode_passes"].as_u64()), (Some(0), Some(1)));
        let mut merged = defaults();
        merged.extend(filled);
        let env = serve_env(&merged, Some(&b200x8())).unwrap();
        assert!(env.contains(&("IG_PRO_FULL_WAVE_DECODE_EVERY", "0".into())));
        assert!(env.contains(&("IG_PRO_FULL_WAVE_DECODE_PASSES", "1".into())));
        assert!(!env.iter().any(|(name, _)| *name == "IG_PRO_NO_MIXED_STEPS"));
        let derived = derived_full_wave(&user);
        assert_eq!(derived["full_wave_decode_every"], serde_json::Value::from(0));
        assert_eq!(derived["full_wave_decode_passes"], serde_json::Value::from(1));
        assert_eq!(derived["full_wave_decode_source"], "auto");
        assert_eq!(derived["long_prefill_interval"], serde_json::Value::from(0));
        let mut interval = user.clone();
        interval.insert("long_prefill_interval".into(), 8.into());
        assert!(validate(&interval).unwrap_err().contains("long_prefill_interval = 8 needs no_mixed_steps = true"));
        user.insert("full_wave_decode_every".into(), 6.into());
        assert!(validate(&user).unwrap_err().contains("full_wave_decode_every = 6 needs no_mixed_steps = true"));
    }

    /// A table that turns the rule off with `full_wave_decode_every = 0` alone, as before the
    /// defaults changed, still validates: the passes it leaves out become 1. The defaults (and a
    /// table that sets both keys) are "set" in `--print-config`.
    #[test]
    fn full_wave_decode_every_zero_alone_turns_the_rule_off() {
        let mut user = ConfigTable::new();
        user.insert("full_wave_decode_every".into(), 0.into());
        assert_eq!(validate(&user), Ok(()));
        let mut filled = user.clone();
        assert!(fill_full_wave_keys(&mut filled).unwrap().contains("full_wave_decode_every = 0"));
        assert_eq!(filled["full_wave_decode_passes"].as_u64(), Some(1));
        let derived = derived_full_wave(&user);
        assert_eq!(derived["full_wave_decode_passes"], serde_json::Value::from(1));
        assert_eq!(derived["full_wave_decode_source"], "auto");
        let defaults_derived = derived_full_wave(&ConfigTable::new());
        assert_eq!(defaults_derived["full_wave_decode_every"], serde_json::Value::from(8));
        assert_eq!(defaults_derived["full_wave_decode_passes"], serde_json::Value::from(4));
        assert_eq!(defaults_derived["full_wave_decode_source"], "set");
        user.insert("full_wave_decode_passes".into(), 1.into());
        assert_eq!(fill_full_wave_keys(&mut user.clone()), None);
        assert_eq!(derived_full_wave(&user)["full_wave_decode_source"], "set");
    }

    #[test]
    fn b4_is_on_by_default_and_its_prerequisites_are_refused_with_the_keys() {
        let with = |pairs: &[(&str, serde_json::Value)]| {
            let mut sched = ConfigTable::new();
            for (key, value) in pairs {
                sched.insert((*key).into(), value.clone());
            }
            validate(&sched)
        };
        assert_eq!(with(&[]), Ok(()), "the defaults have every prerequisite");
        let env = worker_env(&defaults(), None).unwrap();
        for name in ["IG_PRO_VARLEN_RESIDENT_META", "IG_PRO_C4_DEVICE_PLAN"] {
            assert!(env.iter().any(|(n, _)| *n == name), "{name} on by default");
        }
        // The resident metadata off alone: the device selection (still on) refuses, saying how.
        let refused = with(&[("varlen_resident_meta", false.into())]).unwrap_err();
        assert!(refused.contains("c4_device_plan = true needs varlen_resident_meta = true")
                && refused.contains("set c4_device_plan = false"), "{refused}");
        assert_eq!(with(&[("varlen_resident_meta", false.into()), ("c4_device_plan", false.into())]), Ok(()));
        // Varlen prefill off (with the unpadded tails off, which refuse first): the device selection
        // refuses, then the resident metadata, then the fused query (H5), until all are off.
        let no_varlen = [("varlen_prefill", serde_json::Value::from(false)), ("variable_unpadded_tails", false.into())];
        let refused = with(&no_varlen).unwrap_err();
        assert!(refused.contains("c4_device_plan = true needs varlen_prefill = true")
                && refused.contains("set c4_device_plan = false"), "{refused}");
        let mut pairs = no_varlen.to_vec();
        pairs.push(("c4_device_plan", false.into()));
        let refused = with(&pairs).unwrap_err();
        assert!(refused.contains("varlen_resident_meta = true needs varlen_prefill = true")
                && refused.contains("set varlen_resident_meta = false"), "{refused}");
        pairs.push(("varlen_resident_meta", false.into()));
        // Then the fused query (H5, on by default), also a varlen prefill operator.
        let refused = with(&pairs).unwrap_err();
        assert!(refused.contains("varlen_fused_query = true needs varlen_prefill = true")
                && refused.contains("set varlen_fused_query = false"), "{refused}");
        pairs.push(("varlen_fused_query", false.into()));
        assert_eq!(with(&pairs), Ok(()));
        let mut off = defaults();
        off.insert("c4_device_plan".into(), false.into());
        off.insert("varlen_resident_meta".into(), false.into());
        let env = worker_env(&off, None).unwrap();
        assert!(!env.iter().any(|(n, _)| *n == "IG_PRO_VARLEN_RESIDENT_META" || *n == "IG_PRO_C4_DEVICE_PLAN"));
    }

    #[test]
    fn a_missing_key_or_a_wrong_type_is_an_error() {
        let mut sched = defaults();
        sched.remove("spin_wait");
        assert!(worker_env(&sched, None).unwrap_err().contains("spin_wait"));
        let mut sched = defaults();
        sched.insert("spin_wait".into(), "yes".into());
        assert!(worker_env(&sched, None).unwrap_err().contains("expected a boolean"));
    }

    #[test]
    fn default_config_holds_only_tunables_and_matches_the_profile() {
        let table: toml_lite::Table = toml_lite::parse(DEFAULT_CONFIG).unwrap();
        let allowed = ["max-model-len", "max-queued-requests", "kv-host-cache-size", "shutdown-timeout"];
        for key in table.top.keys() {
            assert!(allowed.contains(&key.as_str()), "{key} is not a tunable");
        }
        let sched = defaults();
        assert!(!table.scheduler.is_empty());
        for (key, value) in &table.scheduler {
            let want = sched.get(key).unwrap_or_else(|| panic!("[scheduler] {key} is not a profile key"));
            assert_eq!(&scalar(want), value, "[scheduler] {key}");
        }
        // The default deployment serves the checkpoint's full context, the profile's limit; the
        // engine geometry stays the official one, the rest is the long region's.
        assert_eq!(crate::profile::MAX_MODEL_LEN, 1 << 20);
        assert_eq!(table.top.get("max-model-len"), Some(&crate::profile::MAX_MODEL_LEN.to_string()));
        assert_eq!(table.scheduler.get("max_context").map(String::as_str), Some(OFFICIAL_MAX_CONTEXT.to_string().as_str()));
        let queued = (crate::backend::OWNERS * 2 * crate::backend::SLOTS_PER_OWNER).to_string();
        assert_eq!(table.top.get("max-queued-requests"), Some(&queued));
    }

    /// Enough TOML for the flat defaults file: `key = scalar` lines, one
    /// `[scheduler]` table, comments. Keeps the crate free of a toml
    /// dependency (oss-core parses the real thing).
    mod toml_lite {
        use std::collections::BTreeMap;

        #[derive(Default)]
        pub struct Table {
            pub top: BTreeMap<String, String>,
            pub scheduler: BTreeMap<String, String>,
        }

        pub fn parse(text: &str) -> Result<Table, String> {
            let mut table = Table::default();
            let mut in_scheduler = false;
            for (i, raw) in text.lines().enumerate() {
                let line = raw.split('#').next().unwrap().trim();
                if line.is_empty() {
                    continue;
                }
                if line.starts_with('[') {
                    if line != "[scheduler]" {
                        return Err(format!("line {}: only [scheduler] is allowed", i + 1));
                    }
                    in_scheduler = true;
                    continue;
                }
                let (k, v) = line.split_once('=').ok_or_else(|| format!("line {}: not key = value", i + 1))?;
                let v = v.trim().trim_matches('"').to_string();
                let into = if in_scheduler { &mut table.scheduler } else { &mut table.top };
                if into.insert(k.trim().to_string(), v).is_some() {
                    return Err(format!("line {}: duplicate key", i + 1));
                }
            }
            Ok(table)
        }
    }
}
