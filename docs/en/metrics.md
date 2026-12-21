# Health checks and metrics (language models)

This page covers the four language models: GLM-5.3, DeepSeek-V4-Pro, DeepSeek-V4.1-Flash and Hy4. The
video model MiniMax-H3 has its own metrics, listed in [its API page](api-mxh3.md#5-metrics).

`/health`, `/health_generate` and `/metrics` are on by default and need no API key, even when the server
is started with `--api-key`.

## 1. Health checks

| Endpoint | What it checks | Answer |
|---|---|---|
| `GET /health` | The server's state, without touching the GPUs | 200 when ready. 503 with the reason while starting (`starting`), warming up (`warming up`), shutting down (`draining`), or after a backend failure (`failed: ...`) |
| `GET /health_generate` | That a request goes through: one token, greedy, through the same path as a client request | 200 when the token comes back within 30 s. 503 when the server is not ready or warmed up, when the generation fails, or when the server is full and refuses new requests (`generation failed: ...`) |

`/health` is cheap and can be polled often. `/health_generate` takes a slot and a little GPU time, and
answers 503 under overload, when every slot is busy. Use it for a deeper check at a low rate, not as a
probe that restarts the server.

A start-up can take many minutes: the first start prepares the runtime artifacts from the weights, and
with a large host cache tier the server pins that memory before it reports ready (see each model's
quick start). A Kubernetes example:

```yaml
startupProbe:            # first start: preparing artifacts, loading weights, warm-up
  httpGet: {path: /health, port: 30000}
  periodSeconds: 10
  failureThreshold: 360  # up to 60 minutes
readinessProbe:          # take the pod out of the service while it drains or has failed
  httpGet: {path: /health, port: 30000}
  periodSeconds: 5
livenessProbe:
  httpGet: {path: /health, port: 30000}
  periodSeconds: 30
  failureThreshold: 4
```

`GET /get_server_info` returns the configuration, the capabilities and the current load of each
data-parallel rank as JSON, for a look by hand.

## 2. Prometheus metrics

`GET /metrics` answers in the Prometheus text format (version 0.0.4). It is on by default;
`--enable-metrics false` (or `enable-metrics = false` in the config file) turns it off, and the endpoint
then answers 404. A scrape configuration:

```yaml
scrape_configs:
  - job_name: inferground
    scrape_interval: 15s
    static_configs:
      - targets: ["inference-host:30000"]
```

The server's own metrics start with `inferground:` and carry the label `model_name`, the served model
name. Two standard process gauges have no prefix and no label.

### 2.1 Metrics of every language model

| Metric | Type | Labels | Meaning | SGLang 0.5.23 |
|---|---|---|---|---|
| `inferground:requests_total` | counter | `route` (`chat`, `completions`, `messages`), `status` (HTTP status) | Requests to `/v1/chat/completions`, `/v1/completions` and the Anthropic `/v1/messages`, by their HTTP status; overload refusals count as 503 | `sglang:num_requests_total` |
| `inferground:prompt_tokens_total` | counter | | Prompt tokens of the requests admitted | `sglang:prompt_tokens_total` |
| `inferground:generation_tokens_total` | counter | | Output tokens sent | `sglang:generation_tokens_total` |
| `inferground:prompt_tokens_cached_total` | counter | | Prompt tokens served from any prefix cache tier, counted when a request ends | `sglang:cached_tokens_total` (summed over `cache_source`) |
| `inferground:aborted_requests_total` | counter | | Requests the engine ended as aborted: the abort endpoint, a cancellation, shutdown | `sglang:num_aborted_requests_total` |
| `inferground:client_disconnects_total` | counter | | Requests cancelled because the client closed the connection | none |
| `inferground:num_running_reqs` | gauge | | Requests running on the GPUs | `sglang:num_running_reqs` |
| `inferground:num_queue_reqs` | gauge | | Requests waiting for a slot | `sglang:num_queue_reqs` |
| `inferground:kv_used_pages` | gauge | `rank` | KV cache pages in use on each data-parallel rank. Pages, not tokens: the tokens per page depend on the model | `sglang:num_used_tokens` (in tokens) |
| `inferground:router_in_flight` | gauge | `rank` | Requests the front end's data-parallel router has sent to each rank and that are not finished | none |
| `inferground:time_to_first_token_seconds` | histogram | | From the moment the request is handed to the engine (after parsing and tokenization) to its first output token | `sglang:time_to_first_token_seconds` |
| `inferground:inter_token_latency_seconds` | histogram | | Time between two outputs, divided by the tokens the later one carried (speculative decoding sends several at once) | `sglang:inter_token_latency_seconds` |
| `inferground:e2e_request_latency_seconds` | histogram | | From the moment the request is handed to the engine to its end | `sglang:e2e_request_latency_seconds` |
| `inferground:worker_processes` | gauge | | Worker processes of this server (one per GPU) | none |
| `inferground:worker_resident_memory_bytes` | gauge | | Resident memory of the workers, summed | none |
| `inferground:worker_open_fds` | gauge | | Open file descriptors of the workers, summed | none |
| `process_resident_memory_bytes` | gauge | none | Resident memory of the front-end process | same name |
| `process_open_fds` | gauge | none | Open file descriptors of the front-end process | same name |

The three histograms share these bucket bounds, in seconds: 0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08,
0.1, 0.25, 0.5, 0.75, 1, 2.5, 5, 7.5, 10, 20, 40, 80, 160, 640, 2560.

### 2.2 Metrics of one model

Each model adds its own counters, also with the `inferground:` prefix. The ones on the cache tiers stay
at 0 while those tiers are off, as they are by default. These counters describe each engine's internals:
their names can change between releases, and the [changelog](../../CHANGELOG.md) says when they do.

**GLM-5.3 and Hy4.** Counters per data-parallel rank (label `rank`), with the model's prefix in the name
(`glm53_` or `hy4_`):

| Metric | Meaning |
|---|---|
| `<model>_prefix_host_hit_tokens_total` | Prompt tokens hit on the host tier and loaded back |
| `<model>_prefix_host_backup_tokens_total` | Tokens backed up to the host tier |
| `<model>_prefix_disk_prefetched_tokens_total` | Tokens prefetched from the disk tier into the host tier |
| `<model>_prefix_disk_prefetch_unfulfilled_tokens_total` | Tokens found on the disk tier that a prefetch could not load |
| `<model>_prefix_disk_backup_pages_total` | Pages written to the disk tier |
| `<model>_prefix_host_load_slot_full_total` | Admissions that found every load-back slot busy (a host hit there was a device miss) |

**DeepSeek-V4.1-Flash.**

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `dsv41f_requests_submitted_total` | counter | | Requests accepted by the backend |
| `dsv41f_requests_rejected_total` | counter | | Requests rejected at admission |
| `dsv41f_requests_inflight` | gauge | `rank` | Requests routed to a rank and not yet ended |
| `cached_tokens_total` | counter | `source` (`device`, `host`, `storage`) | Prompt tokens served from the prefix cache, by the tier that held them; `storage` is read back from disk into the host tier. Present only with the prefix cache on |
| `dsv41f_prefix_host_hit_tokens_total` | counter | | Prompt tokens hit on the host tier and loaded back |
| `dsv41f_prefix_host_backup_tokens_total` | counter | | Tokens written through to the host tier |
| `dsv41f_prefix_host_backup_bytes_total` | counter | | Bytes written through to the host tier |
| `dsv41f_prefix_host_load_back_bytes_total` | counter | | Bytes loaded back from the host tier |
| `dsv41f_prefix_disk_prefetched_tokens_total` | counter | | Tokens prefetched from the disk tier into the host tier |
| `dsv41f_prefix_disk_prefetch_unfulfilled_tokens_total` | counter | | Tokens found on the disk tier that a prefetch could not load |
| `dsv41f_prefix_disk_backup_pages_total` | counter | | Pages written to the disk tier |

The `dsv41f_prefix_*` counters, like `cached_tokens_total`, are sums over the ranks and appear only with
the prefix cache on.

**DeepSeek-V4-Pro.** The scheduler's and the prefix cache's counters, summed over the ranks. The prefix
cache ones appear once the scheduler has reported them. The ones most useful in operation:

- `dsv4pro_retractions_total`: requests taken out of their slot because their GPU's long-context KV
  region ran short; each prefills again and continues. A steady rise means the long-context region is too
  small for the load.
- `dsv4pro_hbm_reserve_dips_total`: allocations at serving time that went below the workers' GPU memory
  reserve.
- `dsv4pro_prefix_hits_total`, `dsv4pro_prefix_cached_tokens_total` and
  `dsv4pro_prefix_prompt_tokens_total`: requests that started at a cached prefix, and the share of prompt
  tokens the prefix cache served.

The full list is in the [appendix](#appendix-deepseek-v4-pro-counters).

## 3. Useful queries

```promql
# Output tokens per second
sum(rate(inferground:generation_tokens_total[1m]))

# Time to first token, p50 and p90 over 5 minutes
histogram_quantile(0.5, sum by (le) (rate(inferground:time_to_first_token_seconds_bucket[5m])))
histogram_quantile(0.9, sum by (le) (rate(inferground:time_to_first_token_seconds_bucket[5m])))

# Time per output token, p50
histogram_quantile(0.5, sum by (le) (rate(inferground:inter_token_latency_seconds_bucket[5m])))

# Share of prompt tokens served from a prefix cache
sum(rate(inferground:prompt_tokens_cached_total[5m])) / sum(rate(inferground:prompt_tokens_total[5m]))

# Requests refused under overload, per second
sum(rate(inferground:requests_total{status="503"}[1m]))

# How even the load is across the data-parallel ranks
max(inferground:router_in_flight) - min(inferground:router_in_flight)

# Memory of the workers, for leak checks over hours
inferground:worker_resident_memory_bytes
```

## 4. Differences from SGLang

- **On by default.** SGLang exports metrics only with `--enable-metrics`.
- **Names.** `inferground:` instead of `sglang:`. Where SGLang has a counterpart (the last column of
  [the shared table](#21-metrics-of-every-language-model)), the name after the prefix is the same or
  close, but some labels differ, so a dashboard built for SGLang needs its queries checked, not only the
  prefix changed.
- **No precomputed rates.** There is no `gen_throughput` or `token_usage` gauge; compute throughput from
  `generation_tokens_total` (see [the queries above](#3-useful-queries)) and KV use from `kv_used_pages`.
- **No streaming label.** SGLang splits time to first token by `is_streaming`; InferGround does not.
- **No speculative-decoding metrics yet.** SGLang exports the acceptance length and rate
  (`sglang:spec_accept_length`, `sglang:spec_accept_rate`); InferGround does not yet export them.
- **Worker memory and file descriptors** are exported, summed over the workers, to watch for leaks in
  long runs.

## Appendix: DeepSeek-V4-Pro counters

All with the `inferground:` prefix and the `model_name` label, summed over the ranks.

| Metric | Type | Meaning |
|---|---|---|
| `inferground:dsv4pro_rounds_total` | counter | Scheduling rounds run by the Pro driver |
| `inferground:dsv4pro_deferred_cancellations_total` | counter | Cancellations held back one round by a verify continuation |
| `inferground:dsv4pro_aborted_requests_total` | counter | Requests ended by cancellation |
| `inferground:dsv4pro_hbm_reserve_dips_total` | counter | Serving-time allocations that went below the worker HBM reserve |
| `inferground:dsv4pro_forecast_requests_total` | counter | Decode steps for which the planner was asked to plan the next step ahead |
| `inferground:dsv4pro_forecast_hits_total` | counter | Next steps the planner planned ahead (decode futures) |
| `inferground:dsv4pro_capacity_fallbacks_total` | counter | Planned-ahead steps dropped because a rank voted they do not fit |
| `inferground:dsv4pro_prefill_chained_total` | counter | Prefill steps launched chained onto the running prefill (prefill futures) |
| `inferground:dsv4pro_chain_extensions_total` | counter | Overlapped follow-up steps that carried a further planned-ahead step |
| `inferground:dsv4pro_continued_steps_total` | counter | Steps the workers ran as verify continuations of their producer |
| `inferground:dsv4pro_continue_grants_total` | counter | Verify continuations granted to the workers |
| `inferground:dsv4pro_graph_episodes_total` | counter | Live decode graph episodes finished |
| `inferground:dsv4pro_mixed_steps_total` | counter | Steps mixing prefill and decode ranks |
| `inferground:dsv4pro_continuation_settle_passes_total` | counter | Batcher passes a cache flush or a drain ran to wait for a verify continuation still running on the workers (0 while the server waits for continuations itself) |
| `inferground:dsv4pro_retractions_total` | counter | Requests taken out of their slot because their GPU's long-context KV region ran short; each prefills its prompt and output so far again and continues |
| `inferground:dsv4pro_unstarted_cancellations_total` | counter | Requests cancelled after their admission to a slot and before their first prefill step ran (no slot to retire) |
| `inferground:dsv4pro_requeued_unstarted_total` | counter | Requests taken out of their slot for their GPU's long-context KV region before their first prefill step ran; each waits in its queue again (nothing to recompute) |
| `inferground:dsv4pro_outside_retirement_episode_ends_total` | counter | Live decode graph episodes ended early because a slot retirement named no request of the step just committed (a long-context retraction of a request between its prefill chunks); the retirement then went to the workers on its own |
| `inferground:dsv4pro_prefix_matched_requests_total` | counter | Requests matched against the prefix cache |
| `inferground:dsv4pro_prefix_hits_total` | counter | Requests that started at a cached prefix |
| `inferground:dsv4pro_prefix_cached_tokens_total` | counter | Prompt tokens served from the prefix cache |
| `inferground:dsv4pro_prefix_prompt_tokens_total` | counter | Prompt tokens of matched requests |
| `inferground:dsv4pro_prefix_match_ns_total` | counter | Front-end time spent matching prefixes (ns) |
| `inferground:dsv4pro_prefix_episode_finishes_total` | counter | Live episodes a prefix match finished |
| `inferground:dsv4pro_prefix_chain_breaks_total` | counter | Prefill chains ended so waiting arrivals are matched |
| `inferground:dsv4pro_prefix_deferred_arrivals_total` | counter | Arrivals held through a verify continuation so they are matched |
| `inferground:dsv4pro_prefix_unmatched_whole_prompts_total` | counter | Whole-prompt requests submitted without a prefix match (they never start at a hit) |
| `inferground:dsv4pro_prefix_evictions_total` | counter | Prefix tree evictions (all owners) |
| `inferground:dsv4pro_prefix_evict_ns_total` | counter | Time spent evicting (ns, all owners) |
| `inferground:dsv4pro_prefix_evicted_full_tokens_total` | counter | Full-KV tokens evicted from the trees |
| `inferground:dsv4pro_prefix_evicted_swa_tokens_total` | counter | SWA tokens evicted from the trees |
| `inferground:dsv4pro_prefix_extra_swa_reclaims_total` | counter | Extra SWA window pages taken back |
| `inferground:dsv4pro_prefix_long_evictions_total` | counter | Room checks that evicted tree pages for the long region (long prefix cache) |
| `inferground:dsv4pro_prefix_long_evicted_full_tokens_total` | counter | Full-KV tokens evicted for the long region (long prefix cache) |
| `inferground:dsv4pro_prefix_long_free_pages` | gauge | Long-region pages free (all owners) |
| `inferground:dsv4pro_prefix_finish_skips_total` | counter | Finished requests freed without a tree insert |
| `inferground:dsv4pro_prefix_checkpoints_total` | counter | Prompts inserted into the trees right after their prefill |
| `inferground:dsv4pro_prefix_checkpoint_page_skips_total` | counter | Checkpoints skipped: the request's pages did not cover the prompt |
| `inferground:dsv4pro_prefix_checkpoint_window_skips_total` | counter | Checkpoints skipped: decode had moved the SWA window past the prompt |
| `inferground:dsv4pro_prefix_checkpoint_state_skips_total` | counter | Checkpoints skipped: a page boundary's compressor state rows were missing |
| `inferground:dsv4pro_prefix_finish_tombstone_skips_total` | counter | Finishes whose every new page was a tombstone (no insert at finish) |
| `inferground:dsv4pro_prefix_finish_tombstone_lost_total` | counter | Tombstone finishes whose prompt had not gone in before (lost to the tree) |
| `inferground:dsv4pro_prefix_finish_skip_cursor_ahead_total` | counter | Finishes freed without an insert: KV cursor ahead of the committed tokens |
| `inferground:dsv4pro_prefix_finish_skip_cursor_behind_total` | counter | Finishes freed without an insert: KV cursor behind the committed tokens |
| `inferground:dsv4pro_prefix_finish_skip_pages_total` | counter | Finishes freed without an insert: too few pages for the committed tokens |
| `inferground:dsv4pro_prefix_finish_skip_protected_total` | counter | Finishes freed without an insert: borrowed prefix differs from the tree pages held |
| `inferground:dsv4pro_prefix_finish_skip_ahead_rows_total` | counter | KV rows past the committed tokens over the cursor-ahead finish skips |
| `inferground:dsv4pro_prefix_finish_ahead_inserts_total` | counter | Finishes inserted with the KV cursor one verify step's drafts past the committed tokens |
| `inferground:dsv4pro_prefix_host_hit_tokens_total` | counter | Prompt tokens hit on the host tier and loaded back |
| `inferground:dsv4pro_prefix_host_backup_tokens_total` | counter | Tokens written through to the host tier |
| `inferground:dsv4pro_prefix_host_backup_bytes_total` | counter | Bytes written through to the host tier |
| `inferground:dsv4pro_prefix_host_load_back_bytes_total` | counter | Bytes loaded back from the host tier |
| `inferground:dsv4pro_prefix_host_load_starts_total` | counter | Merged host-tier load-back copies issued (one per wave of matches) |
| `inferground:dsv4pro_prefix_host_load_wait_ns_total` | counter | Time issuing host-tier load-backs and ordering the step after them (ns) |
| `inferground:dsv4pro_prefix_host_load_no_slot_matches_total` | counter | Prefix matches made while every load-back slot was busy (a host part stays on the host) |
| `inferground:dsv4pro_prefix_host_load_probes_total` | counter | Host-tier load-backs measured by a probe match (long prefix cache) |
| `inferground:dsv4pro_prefix_host_load_lent_short_pages_total` | counter | Short-region pages lent for host-tier load-backs (long prefix cache) |
| `inferground:dsv4pro_prefix_host_load_lent_long_pages_total` | counter | Long-region pages lent for host-tier load-backs (long prefix cache) |
| `inferground:dsv4pro_prefix_host_load_room_evicted_full_tokens_total` | counter | Full-KV tokens evicted from the trees to make room for host-tier load-backs (long prefix cache) |
| `inferground:dsv4pro_prefix_host_load_no_room_total` | counter | Host-tier load-backs without device room after eviction; the request ran from its device hit |
| `inferground:dsv4pro_prefix_host_load_probe_mismatches_total` | counter | Host-tier load-backs that differed from their probe; the request ran from its device hit |
| `inferground:dsv4pro_prefix_host_load_start_probes_total` | counter | Extra probes that located where a host-tier load-back starts (long prefix cache) |
| `inferground:dsv4pro_prefix_host_load_late_starts_total` | counter | Host-tier load-backs that start past the device hit (long prefix cache) |
| `inferground:dsv4pro_prefix_disk_prefetched_tokens_total` | counter | Tokens prefetched from the disk tier into the host tier |
| `inferground:dsv4pro_prefix_disk_prefetch_unfulfilled_tokens_total` | counter | Tokens found on the disk tier that a prefetch could not load |
| `inferground:dsv4pro_prefix_disk_backup_pages_total` | counter | Pages written to the disk tier |
| `inferground:dsv4pro_prefix_match_broadcast_ns_total` | counter | Worker round trip of the prefix matches (ns) |
| `inferground:dsv4pro_prefix_match_flushed_commits_total` | counter | Deferred graph commits a prefix match sent on their own |
| `inferground:dsv4pro_prefix_retire_tokens_total` | counter | Finished tokens sent to the trees at retirement |
| `inferground:dsv4pro_prefix_retire_ns_total` | counter | Retirements carrying finished tokens (ns) |
| `inferground:dsv4pro_prefix_admit_ns_total` | counter | Tree match and lock at admission (ns, all owners) |
| `inferground:dsv4pro_prefix_finish_ns_total` | counter | Tree insert at finish (ns, all owners) |
| `inferground:dsv4pro_prefix_release_ns_total` | counter | Tree unlock of unfinished retirements (ns, all owners) |
| `inferground:dsv4pro_prefix_checkpoint_ns_total` | counter | Tree insert after prefill (ns, all owners) |
| `inferground:dsv4pro_prefix_check_events_ns_total` | counter | Per-step tree event checks (ns, all owners) |
| `inferground:dsv4pro_prefix_ensure_room_ns_total` | counter | Room checks before a step, evictions included (ns, all owners) |
| `inferground:dsv4pro_prefix_tree_full_tokens` | gauge | Full-KV tokens the trees hold |
| `inferground:dsv4pro_prefix_tree_swa_tokens` | gauge | SWA tokens the trees hold |
| `inferground:dsv4pro_prefix_unstarted_releases_total` | counter | Prefix matches released for requests cancelled, or returned to the queue, before their first prefill step ran |
| `inferground:dsv4pro_prefix_held_locks` | gauge | Prefix tree locks held (all owners, as each owner last reported; every owner reports when the server goes idle) |
| `inferground:dsv4pro_prefix_waiting_pins` | gauge | SWA pages pinned for matched requests not resident yet (all owners, as each owner last reported) |
