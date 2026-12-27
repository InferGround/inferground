//! Compile-time profile of DeepSeek-V4-Pro on the selected hardware: the
//! defaults are the official recipe.
use anyhow::Result;
use inferground_backend::profile::{hf_profile, StaticProfile};
use inferground_backend::{BuildInfo, ConfigTable, ModelProfile, WeightsInfo};

pub const MODEL_ID: &str = "dsv4pro";

#[cfg(feature = "hw-b200x8")]
pub const HW: &str = "b200x8";
#[cfg(not(feature = "hw-b200x8"))]
pub const HW: &str = "";

/// The longest `--max-model-len` (the checkpoint's 1M context). The engine's geometry stays the
/// official 9472 positions (`[scheduler] max_context`); a request past it uses the workers' long
/// region (`[scheduler] long_pool_pages`). The default deployment value is the default config's.
pub const MAX_MODEL_LEN: u32 = ig_engine::pro_geometry::LONG_MAX_CONTEXT as u32;

/// Non-zero: this model has a host-memory cache tier. It stays off unless
/// `--kv-host-cache-size` gives a size or `auto` (at most 512 GiB).
pub const KV_HOST_CACHE_BYTES: u64 = 512 << 30;

/// The whole server's own peak host memory with the host tier off (the front end and the eight
/// workers, under the official load on 8x B200, 2026-12-03): about 28 GB of RSS, plus 10% and rounded
/// up to 16 GiB. `--kv-host-cache-size auto` is based on it.
pub const HOST_MEMORY_RESERVE: u64 = 32 << 30;

pub fn build_info() -> BuildInfo {
    BuildInfo {
        model: MODEL_ID.into(),
        hw: HW.into(),
        cuda_arch: option_env!("IG_CUDA_ARCH").unwrap_or("100a").into(),
        kernel_stamp: inferground_backend::prepare::kernel_stamp(include_bytes!("../kernels.toml")),
        deps: vec![
            ("flashinfer".into(), "0.7.1+0b46115d".into()),
            ("sglang".into(), "0.5.22+baa9befa".into()),
        ],
    }
}

/// The official C256 recipe (R2 recipes `f513e`/`e6`), as scheduler keys the
/// live engine reads once it is integrated.
pub fn sched_defaults() -> ConfigTable {
    let mut table = ConfigTable::new();
    let mut set = |key: &str, value: serde_json::Value| {
        table.insert(key.into(), value);
    };
    set("max_context", crate::official::OFFICIAL_MAX_CONTEXT.into());
    set("full_prefill_rows", 8192.into());
    set("packed_prefill_rows", 1024.into());
    set("slots_per_owner", 32.into());
    set("expert_mode", "w4a8".into());
    set("nextn_mtp", true.into());
    set("verify_graph", true.into());
    // Both on by default: sampled
    // requests (min-p and logit bias too) verify NextN drafts through the verify
    // graph's sampling stage; requests with penalties too (per-position penalties
    // on the verify rows). Grammar requests never verify drafts.
    set("sampled_drafts", true.into());
    set("penalty_drafts", true.into());
    set("decode_overlap", true.into());
    set("verify_continue", true.into());
    set("verify_continue_stop_ids", true.into());
    set("paged_compressor_state", true.into());
    set("verify_continue_sampled", true.into());
    set("verify_continue_held", true.into());
    set("verify_continue_near_max", true.into());
    set("variable_packed_prepare", true.into());
    set("variable_span_buckets", true.into());
    set("episode_free_decode", true.into());
    set("varlen_prefill", true.into());
    set("packed_rows_linear", true.into());
    // Resident varlen step metadata and the C4 layers' device selection, on by default
    // (c4_device_plan needs varlen_resident_meta).
    set("varlen_resident_meta", true.into());
    set("c4_device_plan", true.into());
    // Sampling draw fan-out, no drains inside a queued varlen layer, wide slots built at the
    // epoch's start: host-side only, results unchanged bit for bit, on by default.
    set("sampling_fanout", true.into());
    set("varlen_layer_no_sync", true.into());
    set("prebuild_slots", true.into());
    // Grammar spans after a sampling replay draw from the graph's head logits instead of a second
    // projection of the same rows: results unchanged bit for bit, on by default.
    set("bonus_from_graph", true.into());
    set("episode_retire", true.into());
    // Busy-wait on the worker and planner hot loops (host clock and pinning
    // are what the official throughput rests on).
    set("spin_wait", true.into());
    // Planner idle back-off between empty rounds.
    set("idle_delay_ms", 2.into());
    // Resident C4 journal (about 157 MB per GPU).
    set("journal_resident", true.into());
    set("layout_switch_legacy", false.into());
    // Asynchronous prefill; kernel errors surface at the end of the step.
    set("prefill_async", true.into());
    // E-19c prefill chain: serving batcher and worker read-ahead together.
    set("prefill_chain", true.into());
    // CPU pinning: "auto" (from the NUMA topology), "off" or explicit CPUs.
    set("main_cpus", "auto".into());
    set("serve_cpu", "auto".into());
    // DP routing: without the prefix cache the front end's prefix affinity buys
    // nothing, so every request goes to the least-loaded rank (SGLang's
    // in-process DP default). With
    // [scheduler] prefix_cache on, a repeat has to reach the rank whose tree
    // holds it: the threshold then defaults to the router's own 0.3 (a value
    // the user's --config sets still wins).
    set("router_cache_threshold", 1.0.into());
    set("router_cache_threshold_with_prefix_cache", 0.3.into());
    // The workers' cross-request prefix cache, off
    // until its GPU gates pass.
    set("prefix_cache", false.into());
    // Whole variable spans under varlen prefill. Left false here: with the prefix cache off
    // `whole_spans_without_prefix_cache` turns them on (and the unpadded tails off) at start.
    set("variable_whole_spans", false.into());
    // D3: grammar requests in the verify continuation, on by default (needs verify_continue).
    set("verify_continue_grammar", true.into());
    // H5: varlen prefill's fused query head norm + RoPE (SGLang's kernel), on by default after
    // its precision and GPU comparisons (needs varlen_prefill).
    set("varlen_fused_query", true.into());
    // H7: waiting requests bind to owners at admission by prompt length, on by default after its
    // GPU comparison; the prefix cache on turns it off (`official::resolve_late_binding`).
    set("late_binding", true.into());
    // SGLang's shortest-prefill-first admission and prefill order: on by default where it
    // applies, with the prefix cache; the prefix cache off turns it off
    // (`official::resolve_shortest_prefill_first`).
    set("shortest_prefill_first", true.into());
    // Its aging (SGLang's `--shortest-prefill-aging-factor`): 0, SGLang's default, is none; a
    // factor needs shortest prefill first in effect (`official::validate`).
    set("shortest_prefill_aging_factor", 0.0.into());
    // With a factor: the prompt rows an owner prefills after a request arrives before its aging
    // starts; 0 is at once (SGLang's aging has no grace).
    set("shortest_prefill_aging_grace_tokens", 0.into());
    // Shorter prompts take chunks beside a started longer one, and an unused release of the
    // prefill delayer is kept (`ProScheduler::enable_prefill_chunk_sharing`): on by default after
    // its long-conversation comparison; it acts with the prefix cache only.
    set("prefill_chunk_sharing", true.into());
    // The starvation lane of shortest prefill first (`ig_engine::pro_starvation_lane`): off with a
    // wait of 0 seconds; the share acts once a wait is set.
    set("starvation_lane_wait_s", 0.into());
    set("starvation_lane_share", ig_engine::pro_starvation_lane::DEFAULT_SHARE.into());
    // H6: the device block cache's size classes and its every-slot-step scope, on by default after
    // their GPU comparison.
    set("pool_size_classes", true.into());
    set("slot_step_pool", true.into());
    set("variable_tail_padding", true.into());
    // D5a, unpadded tails: the padded tails' cuts without their padding rows (on by default
    // after its GPU comparison; needs varlen_prefill and variable_tail_padding).
    set("variable_unpadded_tails", true.into());
    // Q2.6 16.77: with the prefix cache off, whole variable spans (D5) instead of D5a's cuts
    // while both cut keys keep their defaults (see `official::resolve_variable_cuts`): no
    // prefix hit needs D5a's cut positions then, and every cut costs a prefill step.
    set("whole_spans_without_prefix_cache", true.into());
    // Q2.6 16.80: with the prefix cache off, whole variable spans of up to 2048 rows a step (see
    // `official::resolve_variable_cuts`); on by default after its mixed-load comparison.
    set("variable_rows_2048_without_prefix_cache", true.into());
    set("no_mixed_steps", true.into());
    // Whole-prompt waves under no_mixed_steps: 0 prefills a wave back to back; a pass count
    // decodes once after that many prefill passes in a row while decode work waits (the
    // planner's `ProScheduler::enable_full_wave_decode_every`). 8 by default; a table with
    // no_mixed_steps = false gets 0 when it leaves the key out (`official::fill_full_wave_keys`).
    set("full_wave_decode_every", 8.into());
    // Decode passes per yield of such a wave (the planner's
    // `ProScheduler::enable_full_wave_decode_passes`); more than 1 needs full_wave_decode_every.
    // 4 by default; 1 when the table leaves it out and full_wave_decode_every is 0.
    set("full_wave_decode_passes", 4.into());
    // Continued chunks wait for the next wave, at most `defer_cap_passes` decode passes (the
    // planner's `ProScheduler::enable_defer_continued_chunks`); needs no_mixed_steps. Off by
    // default: no mixed-load gain on 8x B200 (soak_mix 0.99x of off at concurrency 256).
    set("defer_continued_chunks", false.into());
    set("defer_cap_passes", ig_engine::pro_schedule::DEFAULT_DEFER_CAP_PASSES.into());
    set("variable_prefill_rows", 1024.into());
    // Long context: the workers' long region in book pages per owner ("auto": the fewest that
    // admit a request of `--max-model-len` positions, 0 within the short context, and at the full
    // context with the long prefix cache in effect at least
    // `official::LONG_POOL_PAGES_WITH_LONG_PREFIX_CACHE`; see
    // `official::resolve_long_pool`), the decode passes between two long prefill chunks while
    // decode work waits (0: no limit), and with the long prefill blocks (8192 rows past the short
    // context) the decode passes after each long chunk instead.
    set("long_pool_pages", "auto".into());
    set("long_prefill_interval", 16.into());
    set("long_block_wait", ig_engine::pro_schedule::LONG_BLOCK_WAIT.into());
    // Long prefix cache: with the prefix cache and a long region, the workers' trees keep long
    // requests' long-region pages too, evicted when the long region runs short, and a retracted
    // request is matched again. On by default where it applies: the prefix cache off, or no long
    // region, turns it off (`official::resolve_long_context`); `false` turns it off.
    set("long_prefix_cache", true.into());
    // The long region's sparse attention selects its C4 rows with SGLang 1.0.0's exact top-k
    // (the selected scores are the true top 1024) instead of 297e54f's, which keeps an arbitrary
    // part of a score bin with too many entries. On by default; `false` keeps 297e54f's.
    set("long_exact_topk", true.into());
    table
}

pub fn profile(weights: &WeightsInfo) -> Result<ModelProfile> {
    crate::prepare::check_config(&weights.config).map_err(anyhow::Error::msg)?;
    hf_profile(weights, &StaticProfile {
        served_name: "deepseek-v4-pro",
        architectures: &["DeepseekV4ForCausalLM"],
        // SGLang names (`function_call_parser.py`, `reasoning_parser.py`).
        tool_parser: Some("deepseekv4"),
        reasoning_parser: Some("deepseek-v4"),
        max_model_len: MAX_MODEL_LEN,
        sched_defaults: sched_defaults(),
        default_max_queued_requests: crate::backend::DEFAULT_MAX_QUEUED as u32,
        default_kv_host_cache_bytes: KV_HOST_CACHE_BYTES,
    })
}

#[cfg(test)]
mod tests {
    /// No prefix affinity by default; the router's own 0.3 once the prefix
    /// cache is on (the front end derives it; `--print-config` and
    /// /get_server_info show the source).
    #[test]
    fn the_router_threshold_follows_the_prefix_cache() {
        let table = super::sched_defaults();
        assert_eq!(table["prefix_cache"], serde_json::Value::Bool(false));
        assert_eq!(table["router_cache_threshold"].as_f64(), Some(1.0));
        assert_eq!(table["router_cache_threshold_with_prefix_cache"].as_f64(), Some(0.3));
    }
}
