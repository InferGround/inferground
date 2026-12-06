//! Event-based stage timing of the batch prefill forward (measurement only,
//! default off, env IG_PREFILL_STAGE_PROFILE).
//!
//! Why this exists. The R6np lane's merged 8 x 128 prefill reads 2.6-5.7 s per
//! run (median about 3.8-5.0 s) against vLLM's 237.7 ms for the same cell, and
//! the engine line carries only prefill_ms: nothing decomposes the forward.
//! Two cheaper hypotheses are already closed on the same lane -- the block-size
//! sweep refuted the width/capacity hypothesis (a measured run) and
//! IG_PREFILL_HOST_PROF measures host wall, not the device spans -- so the
//! remaining question ("which part of the forward owns the device time, and how
//! much of the forward is host seam at all") needs device-side timestamps at
//! the stage boundaries that actually exist in this code path.
//!
//! What it measures. The batch prefill forward records a chain of
//! timing-enabled CUDA events on its own stream and the window between two
//! consecutive events is charged to the event that OPENS it. The tags are:
//!
//!   dense   the dense projections: the hc-pre + q/kv (and comp/idx)
//!           projection group at the head of phase_a, and the o-projection +
//!           hc-post group at the head of the attention back half.
//!   kv      the KV append: the run lane's batched kv store
//!           (dsv4_kv_store_block + the FMHA page-row mirror), the
//!           compressor/indexer recursion steps that follow it, and the ring
//!           push (copy_d2d into the per-sequence SWA ring).
//!   attn    the fmha/attention call: fmha_attend_batch (or fmha_attend_row on
//!           the per-token fallback).
//!   plan    the trtllm prefill block's CSR/plan construction: dev_csr_merged
//!           at the prepared capacity stride (rows_cap) plus the finalize
//!           accumulator clear.
//!   expert  the local expert chain: run_layer (the trtllm-gen FP4 chain) --
//!           the DeepEP dispatch/combine around it are hook work and land in
//!           other, which is what makes "chain" vs "seam" separable.
//!   other   everything else: the engine/block prologue, the ffn front half
//!           (hc-pre + ffn norm + router + shared expert), the layer tail
//!           (phase_c), the output head, and every host seam between stages.
//!
//! Recording points. One event is recorded per boundary, i.e. six point KINDS
//! per layer: the layer entry (opens dense), the attention-section entry
//! (closes dense), the per-run KV store / fmha call / ring push (kv, attn, kv)
//! and the run end (other), the attention back half (opens the second dense
//! window), the ffn front (other), the plan build and the expert chain. A
//! 43-layer 8-sequence forward therefore records about 1.7k events; that is
//! host-side event traffic only (one create + one record per mark, one elapsed
//! per window), constant per forward, and the only added device-side call is
//! the single finish drain.
//!
//! Not separable, therefore documented instead of invented:
//!   * On the per-token fallback of the run loop (indexer gate open) the KV
//!     store and the attention interleave per token; that whole run is charged
//!     to attn, and kv only carries the batched lanes. The R6np cell never
//!     opens the indexer gate in its first chunk, so the lease reads the
//!     batched lane only.
//!   * The shared expert and the router are dense GEMMs but not projections;
//!     they stay in the ffn front (charged to other before round two's split,
//!     then to ffn) rather than being split into a seventh stage.
//!   * A plan/expert pair exists only on the trtllm prefill arm
//!     (IG_EXPERT_TRTLLM_PREFILL=1); on any other expert lane there is no mark
//!     between the end of phase_a and the layer tail, so the whole MoE block
//!     (the per-sequence chain included) is charged to ep's first window and
//!     both plan and expert read 0.
//!
//! Cost accounting. The windows tile the measured span with no gap and no
//! overlap, so plan+expert+attn+dense+kv+other == total by construction:
//! total_ms is the first-to-last event delta (engine prologue through the
//! output head) and other_ms is the residual, which also absorbs the
//! per-window rounding of cudaEventElapsedTime (it can therefore never break
//! the identity). other is large when the forward is host-seam bound, which is
//! exactly the question the lane cannot answer today.
//!
//! Non-perturbation contract:
//!   * default off: unset / "" / "0" arms nothing; on() is one cached bool,
//!     mark() returns on one cached bool load, and no event is created,
//!     recorded or queried and no buffer is allocated;
//!   * any other value is refused by name (PREFILL_STAGE_PROFILE_REFUSED)
//!     before the first forward, never read as "off" (the silent-eager lesson);
//!   * armed: the only device calls that did not exist are one
//!     cudaEventCreateWithFlags + cudaEventRecord per mark and the
//!     cudaEventElapsedTime reads at the end of the forward; the finish also
//!     drains the stream once (the output head's logits readback has already
//!     drained it, so on the merged prefill cell this drain is a no-op);
//!   * no kernel, no numeric change, no launch-order change: an armed run
//!     produces the same ids as the uninstrumented run;
//!   * events are created lazily by the first mark of an armed forward and are
//!     destroyed when that forward's recorder drops (the XTimeEvent Drop).
//!
//! Capture guard. A record inside a captured region is illegal for this
//! instrument (the replay would re-stamp capture-time events and the readback
//! would be meaningless), so mark() refuses with the named
//! PREFLOW_STAGE_SKIP reason=inside_capture line and drops the recorder; the
//! batch prefill body is eager by design (the whole-step graph owns the decode
//! bucket only), so on the R6np lane this line must never appear.
//!
//! One line per prefill forward plus one per-run aggregate:
//!
//!   ds: PREFLOW_STAGE n=<seqs> plan_ms=.. expert_ms=.. attn_ms=.. dense_ms=..
//!       kv_ms=.. other_ms=.. total_ms=.. (event-based CUDA timestamps ...)
//!   ds: PREFLOW_STAGE_SUMMARY forwards=.. ... (mean per forward)
//!
//! The aggregate prints when the prefill section ends, i.e. when the batch
//! entry next sees an empty/decode-shaped forward (the first decode step). A
//! process that never decodes prints only the per-forward lines.
//!
//! The section group (PREFLOW_SECTION). The six tags above tile ONE forward,
//! and on the R6np lane the eight staged forwards summed to 1.6-1.7 s against a
//! 3.8-5.0 s `prefill_ms`, i.e. 2.2-3.4 s -- the single largest term -- sat
//! outside every mark and could only be inferred. The section group brackets
//! that remainder with host-wall `Instant` spans (no CUDA event: the section
//! spans the driver and the call boundary, not one stream) around the whole
//! prefill section and its pre-stages:
//!
//!   section_enter  the driver's prefill window opens; the entry label names
//!                  the exact statement (on the R6np lane `prefill_t0` in
//!                  ig-ep-cli's `run_dp_batch_n`, which is the instant
//!                  `prefill_ms` is timed from).
//!   setup_kv       the paged-KV pool ensure plus the per-sequence stable-slot
//!                  alloc / recursion-state reset / page-table detach, i.e.
//!                  "the KV allocation and zeroing per sequence".
//!   setup_weights  the host weight store's slab resolution inside the MoE
//!                  block (host read + staging copy or async H2D), i.e. the
//!                  expert weights' first read.
//!   setup_prompt   the driver's per-sequence prompt/token staging into the
//!                  batch item (the token load).
//!   forwards       the sum of the PREFLOW_STAGE `total_ms` values printed
//!                  inside the section (the six-mark span of every forward).
//!   epilogue       per forward the host span after its last mark (output
//!                  head, logits readback sync, phase_epilogue) summed over
//!                  the section, plus the section's own close (the final
//!                  `ig_kernels::sync()` and the epilogue hooks).
//!   section_exit   the same boundary `prefill_ms` is read at.
//!
//! gap_ms = section_total_ms - forwards_ms is COMPUTED at print time and never
//! stored, so the unaccounted remainder is an explicit number instead of a
//! subtraction the reader has to trust.
//!
//! Nesting, stated once (the line is not a flat partition): setup_kv and
//! setup_weights run inside the forward call, hence inside the forward's own
//! event chain (they land in that forward's first `other` window), so they are
//! already contained in forwards_ms; setup_prompt and epilogue run outside the
//! event chain, so they are parts of gap_ms. Therefore
//! section_total = forwards + gap, forwards >= setup_kv + setup_weights and
//! gap >= setup_prompt + epilogue up to the stream-vs-host clock mismatch (the
//! first lease measured about 3 ms of it), the rest of the gap being the driver
//! seam (logits retrieval and argmax between calls, mark and print overhead).
//!
//! The epilogue split (section group, same switch). epilogue_ms is the term the
//! first section lease could not cut: across three reps it swung from 645 to
//! 4732 ms while the eight forwards stayed within 3 percent (1498/1557/1576),
//! so the drain, not the marked work, carries the prefill's variance. The same
//! host-wall brackets now split it into three spans, taken only while a section
//! is open:
//!
//!   head   the output head / logits compute of one forward: the
//!          `batch_head_tail` bracket. It contains the per-sequence logits D2H
//!          readback (a device wait on the per-sequence lane), which is exactly
//!          what "is the head the wait?" needs separated from the drain.
//!   drain  a `ig_kernels::sync()` wait bracketed by this instrument: the
//!          per-forward event-read drain in `finish_inner` (elapsed() must
//!          never read a pending event) plus the driver's final prefill drain
//!          right before prefill_ms is read.
//!   tail   the rest of epilogue_ms, computed at print time: the last marked
//!          layer's tail (phase_c), the block close, the per-forward logits
//!          retrieval/argmax seam, the moe_trtllm step_end hook and this
//!          instrument's own event read and line print.
//!
//! So epilogue_ms == head_ms + tail_ms + drain_ms by construction (tail is the
//! residual of the two measured spans), and the line's named parts plus the
//! driver seam close the section: forwards + setup_prompt + head + tail + drain
//! + seam == section_total, seam_ms computed at print time (saturated) and
//! expected under one percent of section_total on a healthy section. setup_kv
//! and setup_weights stay nested inside forwards_ms and are therefore NOT terms
//! of that identity (adding them would count them twice).
//!
//! The tail split (section group, same switch, appended fields). The earlier
//! measurement left every millisecond of variance in tail_ms: on the BUP lane the
//! eight n=1 forwards held at 1499-1729 ms while the tail ran 673-3769 ms, and
//! the no-probe BUPB prefill reads 3029 ms, so roughly 1.5 s of the section is
//! not layer compute. The tail bundles five different code paths, and three
//! more host-wall brackets (no CUDA event, no allocation, capture-safe, None --
//! and therefore no clock read -- while disarmed or outside a section) split
//! it:
//!
//!   close    the block close after the last layer, measured at its two real
//!            spans in `forward_dp_batch_states` (`real/dsv4.rs`): the
//!            per-block batch-upload chunk drain (`upload_chunk_drain`, i.e.
//!            BUP's once-per-chunk flush+sync) right after the layer loop, and
//!            the forward-boundary `upload_chunk_drain` + `phase_epilogue`
//!            after the block loop. The head bracket is between the two, so
//!            close and head never overlap.
//!   logits   the driver's per-sequence logits retrieval and host argmax,
//!            measured around the `first_tok` loops in `run_dp_batch_n`
//!            (`bin/ig-ep-cli.rs`): the merged branch's
//!            `for i in 0..seqs { first_tok[i] = Some(argmax(l)) }` and the
//!            per-chunk `first_tok[i] = Some(argmax(l))` after each
//!            per-sequence forward. The `DP_BATCH_NO_LOGITS` completeness
//!            check is not an argmax and stays in tail_rest.
//!   end      `moe_trtllm::step_end()` through the `prefill_ms` read in
//!            `run_dp_batch_n`, closed immediately before `section.finish()`
//!            so the finish call's own bookkeeping and line print stay in
//!            tail_rest.
//!   tail_rest  computed at print time: tail_ms - close - logits - end. It is
//!            what cannot be separated without inventing a boundary: the last
//!            marked layer's `phase_c`, the F5.4 `dspark_capture_batch` tail
//!            capture, this instrument's own event read and line print, the
//!            section close's bookkeeping and every host seam that is not
//!            bracketed above.
//!
//! Therefore close + logits + end + tail_rest == tail by construction (tail_rest
//! is the saturated residual, so a host-clock outlier can never wrap it), and
//! head + drain + close + logits + end + tail_rest == epilogue. The three new
//! parts are nested inside tail_ms, so the section identity above is unchanged
//! and accounted_ns() does not add them twice.
//!
//! The other split (same switch, fields appended after `bad`). With the marks
//! above the per-forward profile read 1.5 ms for plan, 11.6 ms for expert,
//! 5.9 ms for attn, 22.8 ms for dense, 28.4 ms for kv and 75.2 ms for other,
//! i.e. the largest term was the one no mark owned, so the remaining end-to-end
//! gap could only be attacked blind. The same switch now names three of other's
//! regions at real boundaries of one forward (real/dsv4.rs, line numbers as of
//! this commit):
//!
//!   ffn    the ffn front: hc-pre + the ffn rms norm + the router GEMM + the
//!          route selection + the shared expert + the route seam into the MoE
//!          block. Opens at `ST_FFN` (real/dsv4.rs:26394, the ffn-half mark in
//!          `phase_a`) and closes at the end of `phase_a` (`ST_EP`,
//!          real/dsv4.rs:27166).
//!   ep     the DeepEP seams around the local expert chain, two windows:
//!          (a) the MoE hook entry + the dispatch issue + its blocking wait,
//!          from the end of `phase_a` (real/dsv4.rs:27166) to the plan mark
//!          (real/dsv4.rs:18919, `run_routed_moe_dg_scratch`); and (b) the chain
//!          exit's combine (row-out pack, notify, combine kernel and its
//!          completion wait, unpack) plus the block-level
//!          `ff_out = moe_blk + shared_out` add (`layer_moe`,
//!          real/dsv4.rs:23163-23172), from the chain-exit mark
//!          (real/dsv4.rs:19015) to the layer-tail mark.
//!   ltail  the layer tail `phase_c`, from the existing mark at
//!          real/dsv4.rs:28778 (`batch_layer_loop`, immediately before
//!          `phase_c`) to the next layer's dense entry (real/dsv4.rs:28505).
//!
//! What the split does NOT separate (documented, not invented):
//!   * inside ffn, hc-pre, the norm, the router GEMM, the route selection, the
//!     shared expert and the route seam stay one window: they are separated by
//!     host statements, not by a boundary an event chain can open without a mark
//!     per statement (six more events per layer). The seam is host work -- a
//!     `route_ev.sync()` (real/dsv4.rs:27004) plus the per-row host `route()`
//!     -- so it shows up as stream idle inside ffn, not as its own field.
//!   * inside ep (a), the hook entry, the dispatch issue and the blocking wait
//!     stay one window: the wait is a host wait inside the hook and the only
//!     stamped boundary inside it is the plan mark. Those two are also what
//!     IG_PROF's ep_disp_wait prices on its own lanes.
//!   * the block-wide un-rope after the run loop and the per-run run-end mark
//!     are the one thing this split left in other_rest; the next block (the
//!     other-rest split) separates them with two marks per layer, so the
//!     344-window seam and the one-launch un-rope get their own fields there.
//!
//! Accounting and tolerance. `other_ms` is still `total_ms` minus the five named
//! stages, so a run's other reading is unchanged by the split and the three
//! parts are NESTED inside it (never added twice). `other_rest_ms` is computed
//! at print time as `other_ms - ffn - ep - ltail` (saturated), so
//! ffn + ep + ltail + other_rest == other by construction (and `other_closes()`
//! states it as a check). The split cuts ONE window per layer -- the ffn and the
//! chain-exit marks are re-tagged existing boundaries, the end-of-`phase_a` mark
//! is the only new event, 43 per forward -- and each cut re-rounds one
//! `cudaEventElapsedTime` delta (~0.5 us), i.e. ~0.02 ms per forward against the
//! 75 ms other, so the documented tolerance is 0.1 percent of other_ms. The line
//! keeps every existing field byte for byte and appends `ffn_ms`, `ep_ms`,
//! `ltail_ms` and `other_rest_ms` after `bad`.
//!
//! The kv split and the other-rest split (same switch, fields appended after
//! `other_rest_ms`; round two). The round-two measurement opened the next
//! question with the numbers it could read: kv is 227 ms per 8-forward section
//! (28.4 per forward) and other_rest 225 ms (28.1), i.e. 37 percent of the
//! prefill, and neither had a boundary below the whole stage. The same switch
//! now names three slices of each, at boundaries that exist in the batch
//! prefill lane (`real/dsv4.rs`, line numbers as of this commit):
//!
//!   kv_store  the run lane's page write and quantize: one
//!             `dsv4_kv_store_block` launch for the whole run
//!             (real/dsv4.rs:25818), from the `kv` mark (real/dsv4.rs:25816) to
//!             the mark right after its host accounting (real/dsv4.rs:25835).
//!   kv_mirror the bf16 page-row mirror the FMHA pool keeps beside the ring:
//!             the per-row `paged_kv_store_bf16` loop (real/dsv4.rs:25840-25854),
//!             from real/dsv4.rs:25835 to the mark after its closing brace
//!             (real/dsv4.rs:25861). Near-empty when the pool is not mounted,
//!             because the loop only runs `if fmha`.
//!   ring_push the wrap-aware `copy_d2d` loop that copies the run's quantized
//!             rows into the per-sequence SWA ring (real/dsv4.rs:26192-26213),
//!             from the `kv` mark at real/dsv4.rs:26191 to the run-end seam mark
//!             at real/dsv4.rs:26782. NOTE: `dsv4_push_ring_block` is the DECODE
//!             block lane's push (real/dsv4.rs:25798, its only call site); the
//!             prefill lane pushes with `copy_d2d`, so a grep for that symbol
//!             cannot find this window.
//!
//! The kv split is a SECOND classification, not a re-tag: every window above
//! keeps its primary `kv` tag, so `kv_ms` keeps its exact window set (the two
//! added cuts re-round their deltas, nothing else moves) and the three parts
//! are slices of it. `kv_rest_ms` is computed at print time as
//! `kv_ms - kv_store - kv_mirror - ring_push` (saturated), i.e. the
//! compressor/indexer recursion window that follows the mirror
//! (real/dsv4.rs:25862-26023) plus the cut rounding, so
//! kv_store + kv_mirror + ring_push + kv_rest == kv by construction (and
//! `kv_closes()` states it as a check).
//!
//! The kv_rest split (`IG_PREFILL_KV_WINDOWS`, a SUB-SWITCH of the same stage
//! profile, default off; round five) cuts the ONE `kv` window that the residual
//! is made of -- the window `kv_rest_ms` reports, from the mark after the mirror
//! to the attention mark, once per (layer, run) -- into three device windows
//! with two added marks per (layer, run), plus three host brackets that share
//! the same four boundaries:
//!
//!   ctrl      two adjacent event records with no enqueue between them: the
//!             known-zero negative control (the event-record floor).
//!   pre       the host bookkeeping before the indexer launch (`comp_cnt_run`,
//!             the `bf16_base_opt` gate, the skipped compressor branch, the
//!             `n_comp` counter).
//!   idx_tail  the indexer recursion step: ONE `dsv4_comp_step_run` launch on
//!             the 21 ratio==4 layers, plus the `n_idx_comp` counter and the two
//!             `cs_step`/`comp_ns` instants; the existing `ST_ATTN` mark closes it.
//!
//! Every added mark repeats the `ST_KV` tag, so `kv_ms`, `kv_store_ms`,
//! `kv_mirror_ms`, `ring_push_ms` and `kv_rest_ms` keep their exact window
//! sets; the three windows are slices of the residual and their sum is checked
//! against it by `rem_ms = kv_rest - sum(the three)`, printed signed. The line
//! also counts the indexer window a second time under the host-side label that
//! says whether its bracket contains the launch (the 168 windows of the 21
//! ratio==4 layers) or not (the other 176), so the device/host label of the
//! winning window is read per window and not only on average.
//!
//!   seam      the per-run run-end windows: the mark the run loop records once
//!             per (layer, run) -- 344 windows on a 43-layer, 8-sequence
//!             forward -- from real/dsv4.rs:26782 to the next run's first mark
//!             (or to the un-rope mark on the last run).
//!   unrope    the block-wide un-rope (`dsv4_rope_tail_pos`, one launch per
//!             layer, real/dsv4.rs:26810): from the new mark before it
//!             (real/dsv4.rs:26806) to the new mark after its accounting
//!             (real/dsv4.rs:26828).
//!   prologue_final  two disjoint windows in one field, both of them the
//!             forward's own seams: (a) the chain's opening window -- the
//!             engine prologue (`phase_prologue` plus the first
//!             `block_prologue`, which contain setup_kv and setup_weights)
//!             through the first layer entry: the `install` stamp
//!             (prefill_stage.rs:1138) to real/dsv4.rs:29212; and (b) the
//!             layer's post-run-loop window, from real/dsv4.rs:26828 to the
//!             attention back half (real/dsv4.rs:26852): the route-engine
//!             accounting, the token profiler mark and the aux stream's ev1
//!             record.
//!
//! These three are re-tagged existing `other` boundaries (the run-end mark and
//! the chain's opening stamp) plus two new marks per layer (the un-rope's two
//! ends, 86 per forward), so `other_ms` -- the residual of the five named
//! stages -- is unchanged and the three parts are nested inside it.
//! `other_rest_ms` keeps its exact definition (`other - ffn - ep - ltail`), and
//! `other_rest_rem_ms` is computed at print time as
//! `other_rest - seam - unrope - prologue_final` (saturated), so
//! seam + unrope + prologue_final + other_rest_rem == other_rest by
//! construction (`rest_closes()` states it as a check). On the batch prefill
//! lane the remainder reads 0.000 on a healthy forward: every window the event
//! chain charges to other is one of the three parts.
//!
//! What the two splits do NOT separate (documented, not invented):
//!   * the per-token fallback run (an indexer gate open, or a run of one row)
//!     interleaves the store, the mirror, the recursion and the attention per
//!     token and is charged to attn as a whole (real/dsv4.rs:26219), so kv
//!     reads 0 there and the four kv fields read 0 with it; separating them
//!     would move time out of an existing field.
//!   * inside kv_rest the compressor and the indexer recursions are two state
//!     machines inside one host loop with per-emit host work, so a mark per
//!     emit (up to one per token) is not worth its events; the loop's own host
//!     split is already priced by N1-S11a's gf/comp/attn and
//!     cs_step/cs_rd/cs_allow counters, a different instrument.
//!   * inside kv_mirror the per-row launches cannot be separated from each
//!     other (one mark per row), and inside ring_push the loop's host
//!     accounting (`gf_ns`, the host_prof run lap) rides in the same window.
//!   * inside seam the window is host work only -- the run loop's tail and the
//!     next run's head -- so it has no device boundary that could cut it.
//!   * the forward's true close is NOT in this event chain at all: the chain's
//!     last event is the last layer's `ltail` mark, so the output head, the
//!     logits readback, the block close and `phase_epilogue`
//!     (real/dsv4.rs:29134-29142) belong to the section group's host brackets
//!     (head/close/tail_rest) and can never be an event field. That is also why
//!     other_rest_rem is expected to be 0 rather than negative: the close was
//!     never part of other.
//!   * the prologue half of prologue_final contains setup_kv, which the section
//!     group brackets separately; it is NESTED inside prologue_final and must be
//!     read against it, never added to it. setup_weights is NOT inside
//!     prologue_final (it runs in the first layer's MoE weight resolution, i.e.
//!     inside `ffn`): the prologue_final split below names both, the first as a
//!     slice and the second as a companion, and only the slice is additive.
//!
//! The prologue_final split (same switch, fields appended after `kv_rest_ms`;
//! round three). The previous measurement left one number open: after the
//! kv mirror fold the chain's `prologue_final` window is the largest single item
//! in the prefill (48.6 ms per forward, 389 ms per prefill) and it still named
//! two disjoint windows in one field -- the chain's opening window and the 43
//! per-layer final seams. The same switch now slices it, with the same
//! discipline as the kv split (a SECOND classification, never a re-tag):
//!
//!   prologue   the chain's opening window with the setup_kv spans removed:
//!              `phase_prologue` + the first `block_prologue` + the host
//!              statements up to the FIRST DENSE MARK, plus the inter-lap host
//!              work between the two setup_kv spans. The window ends AT the
//!              layer-0 dense mark (real/dsv4.rs, the layer entry), so the dense
//!              window itself is `dense_ms`, not this slice.
//!   setup_kv   the paged-KV pool ensure (the mark opens at real/dsv4.rs:28174,
//!              right after the `SETUP_KV` span's stamp, and closes at 28212
//!              right after its lap) and the per-sequence stable-slot resolve /
//!              recursion-state reset / page-table detach (the second mark opens
//!              at 28255 and closes at 28301). Two windows per forward, both
//!              inside `phase_prologue`, i.e. inside the prologue_final opening
//!              window; both live inside their own `if fmha`, so a lane without
//!              the FMHA pool arms no setup_kv slice and the opening window stays
//!              one prologue slice (there is no pool work to name).
//!   final      the layer's post-run-loop window up to the attention back half:
//!              the route-engine accounting, the token profiler mark and the aux
//!              stream's `ev1.record`, one window per layer (the mark at
//!              real/dsv4.rs:26922). This is the second half of the old field.
//!
//! The split adds four events per forward (two setup_kv spans, two marks each;
//! the two existing `ST_PF` marks only gain a slice tag), so `prologue_final_ms`
//! itself moves by four re-rounded deltas and nothing else: every window keeps
//! its primary tag, and `pf_rem_ms = prologue_final - prologue - setup_kv -
//! final` is computed at print time (saturated), so
//! prologue + setup_kv + final + pf_rem == prologue_final by construction
//! (`pf_closes()` states it as a check). On the batch prefill lane the remainder
//! reads 0.000: every prologue_final window carries one of the three slices.
//!
//! What this split does NOT separate (documented, not invented):
//!   * `setup_weights` is NOT inside prologue_final. The expert weights' first
//!     read is the host weight store's slab resolution inside `dsv4_moe`
//!     (real/dsv4.rs:16889-16968), which runs in the FIRST LAYER's MoE call,
//!     i.e. inside the ffn front (`ffn`, a part of `other`) on the host-MoE
//!     lane and inside the `plan` window inside the device hook. It is printed
//!     as the companion slice `pf_setup_w_ms` (the holder keeps the enclosing
//!     window's tag, so no existing field moves) and must be read against that
//!     window, never added to the PF block.
//!   * the first dense window is NOT a prologue_final window either: the chain's
//!     opening window ends AT its mark. It is printed as the companion slice
//!     `pf_first_dense_ms` (the layer-0 dense mark carries the slice tag, so
//!     `dense_ms` keeps its reading) and read against `dense_ms`.
//!   * inside `prologue` the `phase_prologue` and `block_prologue` halves are
//!     not separated: both are host work of the same engine prologue with no
//!     device boundary of their own, and the plan's question is the opening
//!     window's size, not its two host halves. The section group already
//!     brackets the same span as `S8_ENGINE_PROLOGUE` (host wall).
//!   * inside `setup_kv` the pool ensure is one call and the slot resolve is one
//!     host loop; neither has an inner boundary that could be marked without a
//!     mark per sequence.
//!   * inside `final` the three host steps (route-engine accounting, token
//!     profiler mark, aux `ev1.record`) are one host seam between two device
//!     marks; separating them would need a host clock inside the window, which
//!     is a different instrument (host_prof).
//!
//! Tolerance. The slices are windows of one event chain, so the identity is
//! exact by construction; the only error the split can add is the re-rounding of
//! its four cuts (~0.5 us each), i.e. at most ~2 us against a 48.6 ms field
//! (0.004 percent). The closure check therefore allows the same 1 percent bar
//! the other-rest split uses (`pf_tolerance_ns`), which is what absorbs a
//! printed-field rounding (3 decimals, 1 us) on a small reading as well.
//!
//! The pf_prologue split (same switch, fields appended after
//! `pf_first_dense_ms`; round four). The round-three split closed the
//! prologue_final question: after the kv mirror fold `pf_prologue` carries 28.26
//! of the 29.98 ms per forward (94 percent, i.e. about 226 ms per prefill) and it
//! is the last large block before the end-to-end target, so the same switch now
//! cuts INSIDE that slice. It is a further classification of windows that STAY
//! charged to `pf_prologue` (the third level of this instrument, after the stage
//! tags and the pf slices), never a re-tag, and its fields are appended after
//! `pf_first_dense_ms`:
//!
//!   stage      the token/position staging: the four `upload_table` calls of the
//!              opening block's head -- the prompt token ids, the hc pool slots,
//!              the per-row positions and the per-row page slot table -- one
//!              window each (real/dsv4.rs:block_prologue). On the batched-upload
//!              lane (IG_BATCH_UPLOAD_BATCH=1) each call is a pinned-arena host
//!              copy plus an asynchronous H2D issue and the transfer itself
//!              retires at the block close, so the window reads HOST-staging
//!              time; on the shipped per-upload path each call drains and it
//!              reads the H2D itself.
//!   embed      the head's device work between the token upload and the slot
//!              upload: the q8_0 token embedding launch and the per-row, per-hc
//!              `copy_d2d` rebuild of the hc pool slots (t x n_hc launches).
//!              A LAUNCH-bound window: its host cost is the issue rate of those
//!              copies, not a transfer.
//!   pgt        the page-table / slot-table work of the opening block: the dense
//!              table grow (`dense_emit_block` per missing block), the comp5b
//!              step preparation and the two block-table uploads
//!              (`upload_sliding_bt`, `upload_dense_bt`). Host-build plus H2D.
//!              The stable-slot RESOLVE is not here: it is `pf_setup_kv`, a
//!              sibling slice, and the two are never added together.
//!   mask       the visibility-row (mask) build: the FMHA page-row prewrite of
//!              the opening block -- the persistent page-row arena ensure, the
//!              per-layer `bound_dense_sel` + `fill_page_row` host build and its
//!              upload with the per-layer stream drain. On the batch prefill lane
//!              this window is EMPTY by construction: the prewrite gate is
//!              `fmha && dec_shaped && t > 1` and a chunked prefill carries
//!              multi-row runs, so `dec_shaped` is false and the same build runs
//!              per (layer, sub-chunk) inside the layer loop, i.e. inside
//!              `attn`. `pfp_mask_ms` therefore reads 0.000 there -- a fact, not
//!              a missing cut.
//!   block      the rest of the opening `block_prologue`: the run/kvq checks, the
//!              sharding and graph gates, the capture-limit gate and the graph
//!              epoch gate. Host work with no device boundary of its own.
//!
//! The parts are delimited by fourteen marks inside the opening window plus the
//! mark that closes it in the caller, every one of them a `mark_pfp` / `mark_pf`
//! event whose primary tag is `ST_PF` and whose primary slice is
//! `PF_PROLOGUE`, so `pf_prologue_ms`, `prologue_final_ms`, `other_rest_ms`,
//! `other_ms` and the five named stages keep their exact definitions and window
//! sets. `pfp_rem_ms = pf_prologue - stage - embed - pgt - mask - block` is
//! computed at print time (saturated), so the five parts plus the remainder equal
//! `pf_prologue` by construction (`pfp_closes()` states it as a check). The
//! recorder LATCHES the split to the chain's opening window: a forward whose
//! rows need more than one block re-enters `block_prologue` after the first dense
//! mark, and every `mark_pfp` reached there is a no-op, so the later blocks
//! cannot move a window out of the stage that already owned it.
//!
//! What this split does NOT separate (documented, not invented):
//!   * the remainder is TWO disjoint spans by construction: `phase_prologue`'s
//!     host work after the second setup_kv span (the slot witness, the hc stride,
//!     the batch context take, the row plan and the unit packing) and the host
//!     statements between the block_prologue's return and the first dense mark
//!     (the block-state destructuring, the host_prof lap, the layer-loop entry).
//!     Both are host work of the same engine prologue with no device boundary of
//!     their own, which is why they are one residual and not two parts; the
//!     section group already brackets the same span as `S8_ENGINE_PROLOGUE`.
//!   * inside `pgt` the dense grow is a host loop of `dense_emit_block` calls and
//!     the preparation is one call; a finer cut needs a mark per grown block.
//!   * inside `mask` the host build and the upload are one call per layer with a
//!     stream drain at its end, so the per-layer split would need two marks per
//!     layer (43 x 2 per forward); the window is only armed on the graph-shaped
//!     lane anyway (see above).
//!   * inside `embed` the t x n_hc copies are one loop; a per-copy mark is not
//!     worth its events (the loop's count is what the classification names).
//!   * the opening window's own edges are unchanged: it still starts at the
//!     install stamp and ends at the first dense mark, so this split can move
//!     nothing into or out of `pf_prologue`; it only names what is inside it.
//!
//! Tolerance. The parts are windows of one event chain, so the identity is exact
//! by construction; the fifteen added cuts re-round one `cudaEventElapsedTime`
//! delta each (~0.5 us) and cost their own event records (~1-2 us of host issue
//! each), i.e. at most ~30 us against a 28.26 ms field (0.1 percent). The closure
//! check allows the same 1 percent bar the other splits use
//! (`pfp_tolerance_ns`), which is what absorbs a printed-field rounding (3
//! decimals, 1 us) on a small reading as well.
//!
//! Tolerance. Two cuts per run (kv) and two per layer (un-rope) re-round one
//! cudaEventElapsedTime delta each (~0.5 us): 688 + 86 cuts per forward, i.e.
//! at most one quantum per cut in the worst case (~0.39 ms, 1.4 percent of
//! kv's 28.4 ms) and ~sqrt(N) quanta in practice (~10 us, 0.03 percent). kv's
//! own identity is exact by construction (its three parts are three of its four
//! windows, so their sum can never exceed kv); the other-rest identity allows
//! 1 percent of other_rest, the same bar the section group uses, because
//! `other` is a residual of one total delta and five window sums, so its own
//! rounding can put the three parts a few us above the segment.
//!
//! The ep split (same switch, fields appended after `pfp_rem_ms`; round three).
//! The third-round attribution left one question open: the DeepEP
//! seams are 28.4-42.1 ms per forward -- 23 percent of the prefill, the largest
//! single block -- and nothing below the seam window priced the dispatch side
//! against the combine side, so the one hypothesis the decode lane had already
//! settled (W = `ep_disp_wait` 3.78 ms/step against
//! K = `layer_disp_kern_ns` 2.71, i.e. only 1.07 of the wait removable) could
//! not even be stated for the prefill. The same switch now gives the prefill the
//! same reading, with HOST-WALL brackets (no CUDA event: a host wait has no
//! device boundary) inside the two windows the `ep` tag owns plus the chain
//! between them, so the unit is the ep CYCLE:
//!
//!   epc = ep + plan + expert
//!
//! i.e. from the end of `phase_a` (the `ep` mark, real/dsv4.rs:27967) through
//! the local expert chain (`plan` = the CSR build + finalize clear,
//! real/dsv4.rs:19393, and `expert` = the trtllm chain, real/dsv4.rs:19447) to
//! the layer tail (`ltail`, real/dsv4.rs:29650). `plan` and `expert` are named
//! stages of their own and keep their readings; the four new fields are windows
//! INSIDE `ep`, so this split is a second classification of one tag and never a
//! re-tag or an additional stage:
//!
//!   disp_issue  the dispatch issue: the hook entry (device switch, guards), the
//!               dispatch input pack, the routing widen/upload and the
//!               fixed-receive zeroing, from the hook's first statement
//!               (ig-ep-cli.rs:5929) to the dispatch C ABI entry
//!               (ig-ep-cli.rs:6118). HOST: the path that submits the dispatch.
//!               The copies it issues are launches; their device time retires
//!               inside `disp_wait`.
//!   disp_wait   the blocking wait for arrival: the one `abi::deep_ep_dispatch`
//!               call (ig-ep-cli.rs:6122) plus the side-stream completion event
//!               and the receive-ready stamp S8 (ig-ep-cli.rs:6166), closed at
//!               ig-ep-cli.rs:6170. HOST WAIT: the host is blocked until the
//!               rendezvous delivers this rank's rows, and the pack, the dispatch
//!               kernel and the poll all ride inside this window (see the
//!               inseparables below).
//!   chain       the local expert chain: the two named event windows
//!               `plan_ms + expert_ms` (the CSR build and finalize clear, then
//!               the chain itself). DEVICE: the stream is busy with the chain's
//!               kernels here, and the host is only issuing them.
//!   comb_issue  the combine issue: the chain exit's per-run gate reduction, the
//!               row-out pack and the combine C ABI call (the inline notify plus
//!               the combine launch), from the chain's return (ig-ep-cli.rs:6336)
//!               to the ABI's return (ig-ep-cli.rs:6454). HOST.
//!   comb_wait   the combine wait: the side-stream completion event and the
//!               combine-ready stamp S10 (ig-ep-cli.rs:6509), closed at
//!               ig-ep-cli.rs:6512. HOST WAIT; the combine kernel's device time
//!               rides inside this window.
//!
//! and `ep_rem = ep - (the four parts)` is computed at print time (saturated), so
//! disp_issue + disp_wait + plan + expert + comb_issue + comb_wait + ep_rem ==
//! epc by construction (`ep_closes()` states the ep half as a check, and
//! `ep_cycle_ns()` is the computed parent). The fields are appended after
//! `pfp_rem_ms`, so every existing field keeps its bytes and its position.
//!
//! Device time against host waits, stated once (the answer the round-three
//! attribution asked for):
//!   * HOST WAITS: `disp_wait`, `comb_wait`. They are the only two fields whose
//!     size is the rendezvous rather than work, and they are the pair the decode
//!     lane's attribution called W.
//!   * HOST ISSUE: `disp_issue`, `comb_issue`. They price the host statements
//!     that submit the two collectives (pack/upload/zero, pack/notify/launch).
//!   * DEVICE: `chain` (`plan_ms + expert_ms`), the only part of the cycle whose
//!     window is device-busy; it is the K side of the same reading.
//!   * MIXED (the residual): `ep_rem`, i.e. the phase_a-end to hook-entry gap,
//!     the receive-ready to chain-entry span, the post-combine unpack launch and
//!     the block-level `ff_out = moe_blk + shared_out` add.
//!
//! What the split cannot separate, folded explicitly instead of invented:
//!   * the dispatch issue and its arrival wait are ONE C ABI call on this lane
//!     (`deep_ep_dispatch` issues and then polls the receive counters; the split
//!     ABI `deep_ep_dispatch_issue`/`_wait` is the only place they are two
//!     calls, and the prefill lane runs the monolithic hook by design -- the
//!     split pair is the decoder's). The enqueue therefore sits inside
//!     `disp_wait`, which is why that field is named the WAIT and not the call.
//!   * the dispatch kernel's own device span is inside `disp_wait` and is NOT
//!     priced by this switch: this instrument adds no event to DeepEP's side
//!     stream (that stream's ordering is part of what is being measured). The
//!     K side of the pair is read on that stream by the token profiler's kernel
//!     marks (`TOK_PROF_EP_DISP_KERN_IN/OUT`, armed by IG_PROF_EP), exactly the
//!     column the decode lane's attribution subtracted -- but the shipped per-layer table is taken
//!     by the decode loop and drops the prefill phase's accumulation, so the
//!     prefill W - K needs a prefill-scoped take of those stamps, which is a
//!     separate instrument and is not claimed here.
//!   * the combine notify: with IG_BATCH_COMBINE_PRENOTIFY unset (the default)
//!     the notify rides inside the combine call, so its two cross-rank barriers
//!     are folded into `comb_issue`/`comb_wait`; with the switch armed the notify
//!     is pre-issued before the chain and lands in `ep_rem` instead. The fold is
//!     one-way and named, never silently moved between fields.
//!   * the post-S10 unpack launch and the block-level add happen after
//!     `comb_wait` closes, so they are in `ep_rem` and not in `comb_issue`: the
//!     wait field ends where the decode lane's W ended, at "data ready".
//!   * the `layer_moe` prologue between the `ep` mark and the hook's first
//!     statement (one token-profiler mark, one profiler event record) is in
//!     `ep_rem`.
//!   * on a lane without the trtllm prefill arm there is no plan/expert mark at
//!     all (the whole MoE block is charged to the first `ep` window), so
//!     `chain` reads 0 and the chain's time lands in `ep_rem` -- a fact, not a
//!     missing cut. On the host MoE hook and on the decode lane no bracket is
//!     armed at all, so the four fields read 0 and `ep_rem` equals `ep`.
//!
//! Tolerance. The four parts are host walls inside a stream window, so their sum
//! can sit a few microseconds above `ep` when the two clock domains disagree (the
//! two window edges are `cudaEventRecord`s, whose launch latency is not charged
//! to the host span): the residual saturates and `ep_closes()` forgives the
//! excess only inside `ep_tolerance_ns()` (1 percent of `ep`, the same bar every
//! other split uses). A larger excess means a bracket was armed outside the window
//! it classifies, i.e. a real defect, and it is reported rather than hidden.

//! The pgt split (same switch, fields appended after `ep_rem_ms`; round four).
//! A profile of the merged 1024-row lane put its
//! `pfp_pgt` at 109.337 ms for its one forward against about 6.3 ms per forward
//! on the unmerged lane, and the question it left open is WHICH of the four
//! operations that part covers grows with the row count. The same switch now
//! cuts INSIDE that part -- a further classification of windows that STAY
//! charged to `pfp_pgt` (itself inside `pf_prologue`), never a re-tag -- so
//! `pfp_pgt_ms`, `pf_prologue_ms` and every stage keep their exact readings:
//!
//!   grow      the dense page-table grow: the per-run loop that calls
//!             `dense_emit_block` until the sequence's table reaches
//!             `(pos_tail + 1) / min_ratio` (real/dsv4.rs, the two comp-A
//!             branches). HOST: one free-stack pop and one page-table push per
//!             emitted block, i.e. one emit per `min_ratio` rows of the run.
//!   prep      the comp5b step preparation: the `kv_lens` / `cached` row-index
//!             vectors, `Comp5bCtx::prepare_step` (the per-ratio sequence
//!             offsets, cached and kv lens, compressed position ids, compressed
//!             mask and the five uploads per ratio) and the `slots_bt` vector.
//!             HOST build plus H2D, one call per forward.
//!   sl_bt     the sliding-window block table: `upload_sliding_bt`, one full
//!             `[max_seq, mb]` i32 table build (fill -1, then one filled row per
//!             run) and its H2D, per ratio.
//!   dense_bt  the dense block table: the per-run `dense_blocks_of(..).to_vec()`
//!             gather plus `upload_dense_bt`, one full `[max_seq, bt_cap]` i32
//!             table build and its H2D.
//!
//! and `pgt_rem_ms = pfp_pgt - grow - prep - sl_bt - dense_bt` is computed at
//! print time (saturated), so the four parts plus the remainder equal `pfp_pgt`
//! by construction (`pgt_closes()` states it as a check). The remainder is the
//! `comp5b_ensure` mount or rebuild between the grow and the preparation (a
//! capacity-sized one-time build: the per-layer compressor state pools, the
//! per-ratio block tables and the metadata buffer family), plus the event-record
//! edges of the part marks and the closing cut of the pgt window. That is a FACT
//! of this shape, not a missing cut: the ensure takes no part name because it is
//! an ensure, and on a lane whose geometry is already mounted it reads ~0.
//!
//! Boundaries (real/dsv4.rs, this commit; both comp-A branches carry the same
//! five marks, only one of them runs on a given lane -- the `dec_shaped`
//! one-row-per-run arm or the `!dec_shaped` chunk arm):
//!
//!   part     opens at the mark                     closes at the next mark
//!   grow     `PGT_GROW`, before the grow block      `PGT_NONE`, after it
//!   (none)   `PGT_NONE`, after the grow block       `PGT_PREP`, after the ensure
//!   prep     `PGT_PREP`, after the ensure           `PGT_SL_BT`, before the upload
//!   sl_bt    `PGT_SL_BT`, before the upload         `PGT_DENSE_BT`, before the gather
//!   dense_bt `PGT_DENSE_BT`, before the gather      the closing `PFP_BLOCK` mark
//!
//! What this split does NOT separate (documented, not invented):
//!   * the `comp5b_ensure` call is the REMAINDER, not a part: it is a mount or a
//!     rebuild, so it has no per-forward meaning of its own, and naming it would
//!     invite a one-time capacity cost into a per-forward table. The companion
//!     reading is `pfp_pgt` minus the four parts, which is exactly `pgt_rem_ms`.
//!   * `upload_sliding_bt` loops over the compress ratios inside one call; a
//!     per-ratio cut would need a mark per ratio and the field would only
//!     restate the ratio count, which is a model constant.
//!   * `prep` includes the two row-index `Vec` builds and the `slots_bt` build
//!     around the `prepare_step` call: each is a handful of host stores on the
//!     same statement sequence as the call they feed, so a cut between them
//!     would measure the allocator rather than the step.
//!   * `dense_bt` includes the per-run `dense_blocks_of(..).to_vec()` gather:
//!     it is the upload's own source materialisation (one clone of one row per
//!     run), so it belongs to the same operation. `sl_bt` carries no gather
//!     because its row content is the KV slot number, already in `slots_bt`.
//!   * the four parts are HOST time plus the two uploads' asynchronous H2D
//!     issue: their device retirement is not priced here (it would need a second
//!     event per upload behind the block close), exactly like the pf/pfp cuts.
//!
//! What the split is meant to TEST (stated here so the lease cannot read it as a
//! finding): `grow` is linear in the block's rows and covers the same total on
//! the merged lane as over the eight unmerged forwards; `prep` is linear in the
//! block's new compressed rows (`(pos_tail + 1) / r - pos0 / r`, i.e. rows / 4
//! for the minimum ratio) with a small host constant; `sl_bt` and `dense_bt` are
//! sized by `max_seq` times the per-ratio window / row capacity, i.e. by the
//! LANE'S CAPACITY (`batch_max()`, `pool_slots()`, `ctx`) and NOT by the rows of
//! the forward, so their per-call cost is identical in both lanes; and the
//! remainder is a one-time capacity build whose PRINTED value depends on the
//! number of forwards the summary divides by. The code alone only bounds the
//! four parts; how large each one is, only the lease can say.
//!
//! Tolerance. The parts are windows of one event chain, so the identity is exact
//! by construction; the five added cuts per forward re-round one
//! `cudaEventElapsedTime` delta each (~0.5 us) and cost their own event record
//! (~1-2 us of host issue each), i.e. at most ~10 us against a 109 ms field
//! (0.01 percent). The closure check allows the same 1 percent bar the other
//! splits use (`pgt_tolerance_ns`).

//! The ffn split (same switch, fields appended after `pgt_rem_ms`; round four).
//! The round-four ffn measurement put the merged 1024-row lane's
//! `ffn` at 201.964 ms and left it one window: hc-pre, the ffn rms norm, the
//! router GEMM, the route selection, the shared expert and the route seam were
//! delimited by host statements only (the inseparables block above), so the
//! window's internal split could only be inferred. The same switch now cuts
//! INSIDE that part -- a further classification of windows that STAY charged to
//! `ST_FFN` (the second level of the other split), never a re-tag and never an
//! additional stage, so `ffn_ms`, `ep_ms`, `other` and the five named stages
//! keep their exact readings:
//!
//!   hc      the mHC pre half of the ffn layer input: `mhc_fuse_pre` on the
//!           fused lane (one launch) or its five-launch group, plus the
//!           `ffn_pre` trace dump and the S13a-2 `evD` record.
//!   norm    the ffn rms norm on the hc layer input (`unpack_rms_norm` on this
//!           lane; the `lane_q` / `hc_unpack_lane` branches are other lanes).
//!   router  the router GEMM (`matmul_f32`, still fp32 on the batch lane).
//!   route   the route selection: `hash_topk` or `router_select_bias_at` on
//!           the device-route lane, plus the engine's counter loops. On a
//!           host-seam lane the same window carries the blocking D2H issue too.
//!   shexp   the shared expert and the seam that overlaps it: the split device
//!           hook's pre half when armed, the gate/up GEMMs, swiglu, the down
//!           GEMM, the (empty on the device-route lane) seam harvest, the
//!           S13a-2 read block and the `S2F_TAIL` host lap.
//!
//! and `ffn_rem_ms = ffn - hc - norm - router - route - shexp` is computed at
//! print time (saturated), so hc + norm + router + route + shexp + rem == ffn by
//! construction (`ffn_closes()` states it as a check). The fields are appended
//! after `pgt_rem_ms`, so every existing field keeps its bytes and its position.
//!
//! Boundaries (real/dsv4.rs, this commit; the window opens at the existing
//! `ST_FFN` mark and closes at the existing `ST_EP` mark, so four marks are
//! added per layer and the two edges of the window are untouched):
//!
//!   part     opens at the mark                              closes at the next mark
//!   hc       `ST_FFN` carrying `FFN_HC` (27675)             `FFN_NORM`, after hc-pre (27833)
//!   norm     `FFN_NORM` (27833)                            `FFN_ROUTER`, before the router (27877)
//!   router   `FFN_ROUTER` (27877)                          `FFN_ROUTE`, after the router (27989)
//!   route    `FFN_ROUTE` (27989)                           `FFN_SHEXP`, after the selection (28169)
//!   shexp    `FFN_SHEXP` (28169)                           the existing `ST_EP` (28506)
//!
//! What this split does NOT separate (documented, not invented):
//!   * inside `hc` the fused entry is ONE launch, so the gather, the control
//!     GEMM, the bf16 mirror, the pre-norm and the mix cannot be cut without an
//!     event per kernel; the window prices the group.
//!   * inside `route` the device kernel and the two counter loops are the same
//!     statement sequence; on the host-seam lane the D2H issue that precedes
//!     them lands here too (the same window would then also carry the arrival
//!     wait), which is a fact of that lane and never a moved boundary.
//!   * inside `shexp` the split device hook's dispatch ISSUE rides in this
//!     window (one C ABI call on the side stream): its device time retires in
//!     `ep_disp_wait`, and it is issued between the route mark and the shared
//!     expert by design (the shared expert is what overlaps it), so separating
//!     it would need a mark inside the hook, which is another instrument.
//!   * the route seam harvest (`route_ev.sync`) is empty on the device-route
//!     lane and lands in `shexp` on a host-seam lane; the seam is host work
//!     with no device boundary of its own.
//!   * the S13a-2 read block and the `S2F_TAIL` host lap sit after the seam
//!     harvest and before the closing `ST_EP` mark, so they are charged to
//!     `shexp`; on a lane where IG_PROF is unset they are a cached bool test.
//!
//! Tolerance. The parts are windows of one event chain, so the identity is exact
//! by construction; the four added cuts per layer (172 per forward) re-round one
//! `cudaEventElapsedTime` delta each (~0.5 us) and cost their own event record
//! (~1-2 us of host issue each), i.e. at most ~0.3 ms against a 201.964 ms field
//! (0.15 percent). The closure check allows the same 1 percent bar the other
//! splits use (`ffn_tolerance_ns`).
//!
//! What the split is meant to TEST (stated so the lease cannot read it as a
//! finding): the round-four anatomy proved by A/B that at least 71.436 of the
//! 201.964 ms is not ffn kernel work (four same-shape lanes differing only in
//! attention/KV switches), and bounded the fp32 router GEMM at 17-69 ms from
//! code arithmetic. If `router` takes half the window the router GEMM is the
//! lever; if `rem` or the sum of the five against an nsys busy total dominates,
//! the lever is overlap/host; if the fold-induced idle concentrates in one part,
//! that part names it.

//! Host profiler. The same switch also arms `host_prof` (the S1-S8 host
//! segments, the per-rank TSV and the HOST_PROF witness line) whenever
//! IG_PREFILL_HOST_PROF does not arm it itself, so one measurement run needs
//! one env var. The exact interaction is documented in host_prof's module doc;
//! host_prof's own 0/1 contract and refusal are unchanged.
//!
//! The decode group (second group, IG_DECODE_STAGE_PROFILE). A decode step is not
//! a prefill forward: its stage boundaries sit at different call sites, its
//! question is the local 26 ms of the 29.628 ms/step that ep_disp_wait does not
//! own (the round-two direction doc, open question 2), and the step is
//! the shape the whole-step CUDA graph captures. The group therefore reuses this
//! module's event chain, window tiling, residual rule and refusal naming but has
//! its own switch, its own seven tags (attn, dense, expert, comb, head, kv,
//! other), its own run accumulator and one aggregate line per run:
//!
//!   ds: DECODE_STAGE steps=.. n_min=.. n_max=.. attn_ms=.. dense_ms=..
//!       expert_ms=.. comb_ms=.. head_ms=.. kv_ms=.. other_ms=.. total_ms=..
//!       layers_per_step=.. marks_per_step=.. bad=.. total_min_ms=..
//!       total_max_ms=.. (event-based CUDA timestamps ...)
//!
//! It is fenced off from the prefill group on purpose: the prefill switch arms
//! nothing here and the decode switch arms nothing there, so a lease grep for one
//! line tag can never pick up the other. The capture rule is the strict one --
//! the captured decode graph is refused by name (reason=graph_lane) at the
//! engine's dispatch point and any mark reached inside a capture refuses with
//! reason=inside_capture -- so a measured run is an eager run
//! (IG_EP_CUDA_GRAPH=0) and its numbers are eager-mode only. See the group's own
//! block below for every boundary (file:line), the documented inseparables and
//! the eager-vs-graph comparison rule.
//!
//! English-only code (gate: scripts/check-code-english.sh).

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// The switch.
pub const PREFILL_STAGE_SWITCH: &str = "IG_PREFILL_STAGE_PROFILE";
/// The named refusal of an out-of-contract switch value.
pub const PREFILL_STAGE_REFUSED: &str = "PREFILL_STAGE_PROFILE_REFUSED";
/// The per-forward line tag.
pub const PREFILL_STAGE_LINE: &str = "PREFLOW_STAGE";
/// The warm forward's line tag (measurement hygiene, `IG_PREFILL_HYGIENE`).
///
/// A warm forward is the FIRST prefill forward of a process: the driver runs it
/// before the measured section opens, so every process-global mount (the comp5b
/// pool, the paged-KV pool, the expert weight slab, the plan capacity) is paid
/// outside the measured number. It prints under its own tag -- never
/// `PREFLOW_STAGE` -- and it is never folded into `PREFLOW_STAGE_SUMMARY`, so
/// every existing reader of the stage table keeps reading exactly ONE measured
/// forward and the summary keeps `forwards=1`.
pub const PREFILL_WARM_LINE: &str = "PREFLOW_WARM_FORWARD";
/// The reading rule of the warm line, printed as that line's own tail so the
/// label can never be grepped without it.
pub const PREFILL_WARM_NOTE: &str = "the warm forward of the same-process two-forward hygiene mode (IG_PREFILL_HYGIENE=1, default off): the FIRST prefill forward of this process, run by the driver BEFORE the measured section opens, so every process-global mount is paid here instead of inside the measured number; every field keeps the meaning it has on PREFLOW_STAGE, pgt_rem_ms is the DIRECT reading of the comp5b pool mount (the window opened by mark_pgt_rem and closed by the next pgt part, models/dsv4/b200x8/ig-engine/src/real/dsv4.rs), and the forward is NOT folded into PREFLOW_STAGE_SUMMARY -- the summary printed beside it therefore still reads forwards=1 and describes the measured (second) forward only";
/// The per-run aggregate tag.
pub const PREFILL_STAGE_SUMMARY_LINE: &str = "PREFLOW_STAGE_SUMMARY";
/// The once-per-process arming line.
pub const PREFILL_STAGE_ARMED_LINE: &str = "PREFLOW_STAGE_ARMED";
/// The named skip tag (capture region / unreadable event).
pub const PREFILL_STAGE_SKIP_LINE: &str = "PREFLOW_STAGE_SKIP";

/// Stage tags, in line order for the five named stages (other is the sixth).
pub const ST_PLAN: usize = 0;
/// The local expert chain.
pub const ST_EXPERT: usize = 1;
/// The fmha/attention call.
pub const ST_ATTN: usize = 2;
/// The dense projection groups.
pub const ST_DENSE: usize = 3;
/// The KV append (store, recursion steps, ring push). Its windows also carry a
/// kv sub-tag (see `KV_STORE` / `KV_MIRROR` / `KV_RING`), which is a second
/// classification of the SAME windows: the parts are slices of kv, never
/// separate stages.
pub const ST_KV: usize = 4;
/// Everything not owned by the five named stages (and the residual). Since the
/// other-rest split, no window of the batch prefill lane is charged here -- the
/// residual `other_ms` is computed from total minus the named stages, not from
/// this tag -- but the tag stays in the set as the residual's index and as the
/// landing place of a lane that arms no part mark.
pub const ST_OTHER: usize = 5;
/// The other split (same switch, fields appended after `bad`): the ffn front's
/// own window -- hc-pre + the ffn rms norm + the router GEMM + the route
/// selection + the shared expert + the route seam into the MoE block. See the
/// "other split" block in the module doc for the exact boundaries.
pub const ST_FFN: usize = 6;
/// The other split: the DeepEP seams around the local expert chain -- the MoE
/// hook entry plus the dispatch issue and its blocking wait (up to the plan
/// mark), and the chain exit's combine plus the block-level
/// `ff_out = moe_blk + shared_out` add (up to the layer tail).
pub const ST_EP: usize = 7;
/// The other split: the layer tail (`phase_c`), up to the next layer's dense
/// entry.
pub const ST_LTAIL: usize = 8;
/// The other-rest split (same switch, fields appended after `other_rest_ms`):
/// the per-run run-end seam -- the window the run loop's end mark opens, once
/// per (layer, run), so 344 windows on a 43-layer 8-sequence forward. It was
/// charged to `other` (the residual) before the split, so re-tagging it cannot
/// move an existing field.
pub const ST_SEAM: usize = 9;
/// The other-rest split: the block-wide un-rope (`dsv4_rope_tail_pos`, one
/// launch per layer), between the two new marks that bracket it.
pub const ST_UNROPE: usize = 10;
/// The other-rest split: the forward's two end seams in one field -- the
/// chain's opening window (the engine prologue: phase_prologue plus the first
/// block_prologue, setup_kv/setup_weights included) and the layer's
/// post-run-loop window up to the attention back half (the route-engine
/// accounting, the token profiler mark, the aux stream's ev1 record). Two
/// disjoint windows, one tag, so one field.
pub const ST_PF: usize = 11;
/// Number of tags.
pub const N_TAGS: usize = 12;
/// Number of named stages (the line's five numeric fields before other).
pub const N_NAMED: usize = 5;
/// Number of other-split parts (the three appended fields after `bad`; they are
/// nested inside `other_ms`, never additional stages).
pub const N_PARTS: usize = 3;
/// Other-split part names, in line order (ffn, ep, ltail).
pub const PART_NAMES: [&str; N_PARTS] = ["ffn", "ep", "ltail"];
/// Number of other-rest-split parts (the three appended fields after
/// `other_rest_ms`; they are nested inside `other_rest_ms`, which is itself
/// nested inside `other_ms`, never additional stages).
pub const N_REST_PARTS: usize = 3;
/// Other-rest-split part names, in line order (seam, unrope, prologue_final).
pub const REST_PART_NAMES: [&str; N_REST_PARTS] = ["seam", "unrope", "prologue_final"];
/// Index of `prologue_final` inside `rest_parts_ns` (the field the
/// prologue_final split slices; the other two rest parts are unaffected).
pub const REST_PF: usize = ST_PF - ST_SEAM;
/// Number of kv-split parts (the three appended fields after the other-rest
/// block). They are a SECOND classification of windows whose primary tag stays
/// `kv`, so they never move `kv_ms` and are never added to it.
pub const N_KV_PARTS: usize = 3;
/// kv-split part names, in line order (store, mirror, ring_push).
pub const KV_PART_NAMES: [&str; N_KV_PARTS] = ["store", "mirror", "ring_push"];
/// The kv sub-tag of the page write/quantize (`dsv4_kv_store_block`).
pub const KV_STORE: usize = 0;
/// The kv sub-tag of the bf16 page-row mirror (`paged_kv_store_bf16` loop).
pub const KV_MIRROR: usize = 1;
/// The kv sub-tag of the ring push (the wrap-aware `copy_d2d` loop).
pub const KV_RING: usize = 2;
/// No kv sub-tag: every window `mark` opens carries this, and so does the
/// recursion window, which is what `kv_rest_ms` reports.
pub const KV_NONE: u8 = u8::MAX;
/// The kv_rest split (separate switch `IG_PREFILL_KV_WINDOWS`, a SUB-SWITCH of
/// `IG_PREFILL_STAGE_PROFILE`, default off; round five): THREE device windows
/// that tile the ONE `ST_KV` window per (layer, run) that `kv_rest_ms`
/// reports, so the residual gets a name instead of being inferred from what is
/// left over. Two extra timing events per (layer, run) on the forward's own
/// stream (no new stream, no synchronisation, no D2H, no kernel) and three host
/// brackets that share the same four boundaries, so `device - host` per window
/// is the lag delta of that interval (the same identity the ep-residual split
/// uses).
///
/// The windows, in [`KV_WINDOW_NAMES`] order:
///   ctrl      the NEGATIVE CONTROL: the two adjacent event records that close
///             the mirror slice and open `pre`, with no enqueue between them.
///             Its reading must be the event-record floor, never a window.
///   pre       the host bookkeeping before the indexer launch: the
///             `comp_cnt_run` build, the `bf16_base_opt` gate (false on the
///             batch prefill lane), the compressor branch (skipped when `cbd`
///             is mounted) and the `n_comp` counter step.
///   idx_tail  the indexer recursion step: `dsv4_comp_step_run` (ONE launch,
///             on the 21 ratio==4 layers only) plus the `n_idx_comp` counter and
///             the two `cs_step` / `comp_ns` instants, closed by the existing
///             `ST_ATTN` mark.
///
/// Every mark repeats the `ST_KV` tag, so `kv_ms` keeps its exact window set
/// and the three windows are slices of it (a second classification, never a
/// re-tag). `sum(ctrl, pre, idx_tail)` is therefore the sum of the kv residual
/// windows, and `rem = kv_rest - that sum` is the split's closure check,
/// printed signed: outside 0.010 ms the marks did not tile this lane, and that
/// is reported instead of hidden.
pub const PREFILL_KV_WINDOW_SWITCH: &str = "IG_PREFILL_KV_WINDOWS";
/// The per-forward line of the kv_rest split. Deliberately not a suffix of
/// `PREFILL_STAGE_LINE` or `PREFILL_EP_WINDOW_LINE`, so a lease grep for one
/// group can never pick up another.
pub const PREFILL_KV_WINDOW_LINE: &str = "PREFLOW_KV_WINDOW";
/// The once-per-process arming witness of the kv_rest split (proof the
/// sub-switch was read as armed even if the run dies before a forward closes).
pub const PREFILL_KV_WINDOW_ARMED_LINE: &str = "PREFLOW_KV_WINDOW_ARMED";
/// Number of device windows the kv_rest split reads.
pub const N_KV_WINDOWS: usize = 3;
/// The kv_rest window names, in line order (`ctrl_ms`, `pre_ms`,
/// `idx_tail_ms`).
pub const KV_WINDOW_NAMES: [&str; N_KV_WINDOWS] = ["ctrl", "pre", "idx_tail"];
/// `ctrl`: the known-zero negative control window (two adjacent marks, no
/// enqueue between them).
pub const KVW_CTRL: usize = 0;
/// `pre`: the host bookkeeping between the ctrl marks and the indexer launch.
pub const KVW_PRE: usize = 1;
/// `idx_tail`: the indexer recursion step, closed by the existing `ST_ATTN`
/// mark. Its bracket contains exactly one `dsv4_comp_step_run` on the 21
/// ratio==4 layers and none on the other 22, which is what P3's label reads.
pub const KVW_IDX: usize = 2;
/// The prologue_final split (same switch, fields appended after `kv_rest_ms`):
/// the third round of slices. It is a SECOND classification of the `ST_PF`
/// windows, exactly like the kv slices are of the kv windows, so
/// `prologue_final_ms` keeps its exact window set and the three slices are
/// windows of it, never additional stages.
pub const N_PF_PARTS: usize = 3;
/// prologue_final-split part names, in line order (prologue, setup_kv, final).
pub const PF_PART_NAMES: [&str; N_PF_PARTS] = ["prologue", "setup_kv", "final"];
/// The prologue slice: the chain's opening window with the setup_kv spans
/// removed, i.e. `phase_prologue` + the first `block_prologue` + the host
/// statements up to the first dense mark, plus the inter-lap host work between
/// the two setup_kv spans. Disjoint from `PF_SETUP_KV` by construction (each
/// prologue_final window is charged to exactly one slice).
pub const PF_PROLOGUE: usize = 0;
/// The setup_kv slice: the paged-KV pool ensure and the per-sequence stable-slot
/// resolve / recursion-state reset / page-table detach that the section group
/// brackets as its `SETUP_KV` span. Two windows per forward, inside
/// `phase_prologue`.
pub const PF_SETUP_KV: usize = 1;
/// The final slice: the layer's post-run-loop window up to the attention back
/// half (the route-engine accounting, the token profiler mark, the aux stream's
/// ev1 record), one window per layer -- the second half of the old
/// `prologue_final` field.
pub const PF_FINAL: usize = 2;
/// No prologue_final slice (`u8::MAX`, the same value as `KV_NONE`: a window
/// with no slice is what `pf_rem_ms` reports for its family).
pub const PF_NONE: u8 = u8::MAX;
/// The companion slices printed beside the prologue_final block. They are NOT
/// prologue_final parts: each one is a window that keeps its PRIMARY tag (a
/// "hold" mark, i.e. the window stays charged to the stage or part that already
/// owned it) and is only counted a second time under its slice name, so nothing
/// an existing field reads moves and the PF sum must never include them.
pub const N_SL: usize = 2;
/// Companion slice names, in line order (setup_w, first_dense).
pub const SL_NAMES: [&str; N_SL] = ["setup_w", "first_dense"];
/// The first expert-weight slab resolution (the host weight store's first read:
/// the section group's `SETUP_WEIGHTS` span). On the batch prefill lane it runs
/// inside the first layer's MoE call, i.e. inside the window that encloses it
/// (the ffn front on the host-MoE lane, the plan window inside the device hook),
/// and NOT inside `prologue_final` -- read it against that window and never
/// against the PF block.
pub const SL_SETUP_W: usize = 0;
/// The forward's first dense window: the layer-0 layer-entry dense mark's own
/// window (opened at `real/dsv4.rs`'s layer entry, closed by the next mark).
/// It is a slice of `dense_ms`, not of `prologue_final`; the chain's opening
/// window ends AT this mark, which is why `PF_PROLOGUE` stops there.
pub const SL_FIRST_DENSE: usize = 1;
/// No companion slice: the mark that closes an open slice carries this, and so
/// does every ordinary window.
pub const SL_NONE: u8 = u8::MAX;

// ---------------------------------------------------------------------------
// The attn split (`IG_PREFILL_ATTN_WINDOWS`, a SUB-SWITCH of
// `IG_PREFILL_STAGE_PROFILE`, default off; round five). TWO run-time rungs on
// one implementation:
//
//   L1   six device windows per forward, 3 new event records per layer (129
//        events on the 43-layer model: 2732 -> 2861 marks), the judged rung;
//   L0a  the same six names with ZERO new events: only the three marks that
//        already existed are sub-tagged, so ctrl/comp/post stay EMPTY (n=0) and
//        `prep` is the unsplit layer-front window.
//
// Why the split exists. `attn` was ONE field, but the recorder already held two
// different kinds of window: 43 layer-front windows carrying the compressor's
// launches, and 344 attention-call windows (43 layers x 8 runs). Both are
// `ST_ATTN` marks, so the two-family cut costs zero new events; pricing the
// compressor additionally needs the three L1 marks (ctrl at the front's close,
// comp at the compressor block's close, post at the in-layer descriptor build).
//
// The windows, in [`ATTN_WINDOW_NAMES`] order:
//   prep      the layer-front host bookkeeping (the block-wide rope/qrot prep and
//             the statements up to the compressor block); at L0a this window is
//             the WHOLE layer front, because ctrl/comp/post did not record.
//   ctrl      the NEGATIVE CONTROL: two adjacent event records with no enqueue
//             between them. Its reading must be the event-record floor.
//   comp      the compressor: the per-run `emit_prefill_span` launches plus the
//             one `emit_postprocess`; EMPTY (n=1, ~0 ms) on the layers with no
//             compressor (ratio 0).
//   post      the in-layer descriptor build (host), closed by the existing
//             `kv_store` mark.
//   call      the per-run attention call: upload_table + the host vector/page-row
//             work + pack + dispatch + unpack, closed by the existing `kv ring`
//             mark.
//   fallback  the gate-open per-token interleave (one window per run that took
//             the fallback branch; 0 on this lane).
//
// THE HAZARD (the reason this block is this explicit). `subs` is interpreted in
// the namespace of its primary tag and the accumulation ladder ends with
// `else if sub < N_SL` -- the companion slices (`setup_w`, `first_dense`), which
// live INSIDE other/dense. A part byte numbered 0/1 would therefore leak the
// 46 ms layer-front window into `pf_setup_w`/`pf_first_dense` SILENTLY, and
// `companions_close()` would not catch it (46 < 176 and 46 < 90). Two independent
// defences, both pinned by unit tests that run the real ladder:
//   1. every attn part byte is >= N_SL ([ATTN_PREP] is 2), so the fallback can
//      never match even if the tag branch were deleted;
//   2. `charge_family` tests `t == ST_ATTN` BEFORE the `sub < N_SL` clause, so a
//      byte below N_SL that reaches the ladder is counted as UNATTRIBUTED
//      (`unattributed_n`, printed) instead of being charged to a slice.
//
// Cost (documented, not a benefit): +129 events and +774 `Instant` reads per
// forward at L1 (2 per layer for comp, 2 per run for call), all of it inside
// `attn`; no new stream, no synchronisation, no D2H, no kernel, and no numeric
// change. At L0a: zero new events and zero new clock reads.
// ---------------------------------------------------------------------------

/// The attn split's own sub-switch (`IG_PREFILL_ATTN_WINDOWS`).
pub const PREFILL_ATTN_WINDOW_SWITCH: &str = "IG_PREFILL_ATTN_WINDOWS";
/// The per-forward line of the attn split. Deliberately not a suffix of
/// `PREFILL_STAGE_LINE` / `PREFILL_KV_WINDOW_LINE`, so a lease grep for one group
/// can never pick up another.
pub const PREFILL_ATTN_WINDOW_LINE: &str = "PREFLOW_ATTN_WINDOW";
/// The once-per-process arming witness of the attn split (proof the sub-switch
/// was read as armed, and at WHICH rung, even if the run dies before a forward
/// closes).
pub const PREFILL_ATTN_WINDOW_ARMED_LINE: &str = "PREFLOW_ATTN_WINDOW_ARMED";
/// The named refusal of a value outside the switch contract (never read as
/// "off": a typo must not look like a control rep).
pub const PREFILL_ATTN_WINDOW_REFUSED: &str = "PREFILL_ATTN_WINDOWS_REFUSED";
/// Number of windows the attn split reads.
pub const N_ATTN_WINDOWS: usize = 6;
/// The attn window names, in line order.
pub const ATTN_WINDOW_NAMES: [&str; N_ATTN_WINDOWS] =
    ["prep", "ctrl", "comp", "post", "call", "fallback"];
/// The sub-tag base: every attn part byte is >= `N_SL`, the first of the two
/// defences against the companion-slice fallback (see the block comment above).
pub const ATTN_SUB_BASE: usize = N_SL;
/// `prep`: the layer-front window (the whole front at L0a, the host prep at L1).
pub const ATTN_PREP: usize = ATTN_SUB_BASE;
/// `ctrl`: the known-zero negative control (two adjacent marks, no enqueue).
pub const ATTN_CTRL: usize = ATTN_SUB_BASE + 1;
/// `comp`: the compressor window (the per-run spans plus the one postprocess).
pub const ATTN_COMP: usize = ATTN_SUB_BASE + 2;
/// `post`: the in-layer descriptor build (host).
pub const ATTN_POST: usize = ATTN_SUB_BASE + 3;
/// `call`: the per-run attention call.
pub const ATTN_CALL: usize = ATTN_SUB_BASE + 4;
/// `fallback`: the gate-open per-token interleave.
pub const ATTN_FALLBACK: usize = ATTN_SUB_BASE + 5;
/// Number of HOST-ONLY halves the `call` bracket is split into. This is not a
/// device window count: no mark, event or part byte is added, so
/// `N_ATTN_WINDOWS` and every window-count/event gate stay exactly as they are.
pub const N_ATTN_HOST_SPLIT: usize = 2;
/// The two host-only halves of `call`, in line order.
pub const ATTN_HOST_SPLIT_NAMES: [&str; N_ATTN_HOST_SPLIT] = ["call_head", "call_tail"];
/// `call_head`: from the call bracket's opening stamp to the boundary between
/// the page-row build/four staged uploads and the FMHA launch.
pub const ATTN_CALL_HEAD: usize = 0;
/// `call_tail`: from that boundary to the call bracket's closing stamp.
pub const ATTN_CALL_TAIL: usize = 1;
/// The rung the switch selected. `Off` is the shipped default; `L0a` sub-tags
/// only the three marks that already existed; `L1` adds the three compressor
/// marks and is the only rung whose windows are judged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnRung {
    /// Unset / "" / "0": no event, no clock read, no allocation.
    Off,
    /// `l0a`: six names, zero new events (no negative control, not judged).
    L0a,
    /// `1` / `true`: six windows, three new marks per layer (the judged rung).
    L1,
}

/// Pure value contract of `IG_PREFILL_ATTN_WINDOWS` (unit-testable, no device).
///
/// `1`/`true` selects L1 (the preregistered, judged rung and the only value a
/// measurement arm may carry); `l0a` selects the zero-event two-family cut;
/// unset/""/"0" leaves the shipped path byte for byte. Anything else is the named
/// refusal -- a typo can never read as "off" and be mistaken for a control rep.
pub fn parse_attn_switch(value: Option<&str>) -> Res<AttnRung> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(AttnRung::Off),
        Some("1") | Some("true") => Ok(AttnRung::L1),
        Some("l0a") => Ok(AttnRung::L0a),
        Some(other) => Err(format!(
 "{PREFILL_ATTN_WINDOW_REFUSED}: {PREFILL_ATTN_WINDOW_SWITCH}={other} is not one of 0/l0a/1 (unset and the empty string keep the shipped path byte for byte; l0a sub-tags the three existing ST_ATTN marks and adds no event; 1 adds the three compressor marks of the judged rung; no clamping and no silent fallback)"
        )),
    }
}

/// The cached latch of the attn split's rung, read once per process. A refusal
/// is printed once by name and then reads as `Off` for the rest of the process:
/// the run keeps going (an instrument typo must not kill a lane) but the arming
/// witness says which value was refused, and the payload's P0 rejects the rep
/// because `marks` cannot reach the armed count.
fn attn_rung() -> AttnRung {
    static V: OnceLock<AttnRung> = OnceLock::new();
    *V.get_or_init(|| {
        let raw = std::env::var(PREFILL_ATTN_WINDOW_SWITCH).ok();
        match parse_attn_switch(raw.as_deref()) {
            Ok(rung) => rung,
            Err(why) => {
                if fast_on() {
                    eprintln!("ds: {why} (reading the switch as off; the rep is not a control)");
                }
                AttnRung::Off
            }
        }
    })
}

/// Whether the attn split records at either rung (L0a or L1).
#[inline]
fn attn_windows_on() -> bool {
    attn_rung() != AttnRung::Off
}

/// Whether the L1 marks record (the only rung that adds events or clock reads).
#[inline]
fn attn_l1() -> bool {
    attn_rung() == AttnRung::L1
}

/// The once-per-process arming witness: the switch name, the rung it selected
/// and the window set. Printed only while the stage profile is armed, so a lane
/// without the instrument pays nothing.
fn attn_window_armed_line_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let rung = attn_rung();
        if rung == AttnRung::Off {
            return;
        }
        eprintln!(
 "ds: {PREFILL_ATTN_WINDOW_ARMED_LINE} switch={PREFILL_ATTN_WINDOW_SWITCH} rung={} windows={} new_marks_per_layer={} (device windows on the forward's own stream, no new stream, no synchronisation, no D2H, no kernel; ctrl is the known-zero negative control; at L0a only the three marks that already existed are sub-tagged, so no event and no clock read is added)",
            if rung == AttnRung::L1 { "L1" } else { "L0a" },
            ATTN_WINDOW_NAMES.join(","),
            if rung == AttnRung::L1 { 3 } else { 0 }
        );
    });
}

/// The window index a sub-tag byte names, or `None` when the byte is not an attn
/// part. Pure, so the numbering contract is pinned without a device. A byte below
/// `N_SL` is NOT an attn window even though it is in range of the companion
/// slices: that is the hazard, and returning `None` is what makes the caller
/// report it instead of charging a slice.
#[inline]
fn attn_win_index(sub: u8) -> Option<usize> {
    let s = sub as usize;
    if (ATTN_SUB_BASE..ATTN_SUB_BASE + N_ATTN_WINDOWS).contains(&s) {
        Some(s - ATTN_SUB_BASE)
    } else {
        None
    }
}

/// The window index of an attn part byte: the inverse of [`attn_win_index`],
/// usable in const position so the line's literals and the sub-tag bytes can
/// never drift apart. Only ever called with an `ATTN_*` constant.
#[inline]
const fn attn_win(part: usize) -> usize {
    part - ATTN_SUB_BASE
}

/// Whether an attn-split mark may record. The hold mark is the call that OPENS
/// the `attn` window it names (the stage chain records `ST_ATTN` there), so it
/// admits unconditionally; every added L1 mark admits only while an `attn`
/// window is already open, so a stray call site can neither invent a window nor
/// steal time from a stage this split does not classify. Pure, so the rule is
/// pinned by a unit test without a device.
fn attn_mark_admitted(opener: bool, last: Option<u8>) -> bool {
    opener || last == Some(ST_ATTN as u8)
}

/// The pf_prologue split (same switch, fields appended after
/// `pf_first_dense_ms`): the fourth round, a further classification INSIDE the
/// `pf_prologue` slice. It never re-tags a window: every mark it records keeps
/// the primary tag `ST_PF` and the primary slice `PF_PROLOGUE`, so
/// `pf_prologue_ms` keeps its exact window set and these parts are windows of
/// it, never additional stages.
pub const N_PFP_PARTS: usize = 5;
/// pf_prologue-split part names, in line order (stage, embed, pgt, mask, block).
pub const PFP_PART_NAMES: [&str; N_PFP_PARTS] = ["stage", "embed", "pgt", "mask", "block"];
/// The token/position staging: the four `upload_table` calls of the opening
/// block's head (prompt token ids, hc pool slots, per-row positions, per-row page
/// slot table), one window each. H2D bound on the shipped per-upload path (each
/// call drains) and host-staging bound on the batched-upload lane
/// (IG_BATCH_UPLOAD_BATCH=1: pinned-arena copy plus an async issue, the transfer
/// retiring at the block close, i.e. outside this window).
pub const PFP_STAGE: usize = 0;
/// The head's device work between the token upload and the slot upload: the q8_0
/// token embedding launch and the per-row, per-hc `copy_d2d` rebuild of the hc
/// pool slots (t x n_hc launches). Launch bound: the window prices the issue rate
/// of those copies, not a transfer.
pub const PFP_EMBED: usize = 1;
/// The page-table / slot-table work of the opening block: the dense table grow,
/// the comp5b step preparation and the two block-table uploads. The stable-slot
/// RESOLVE is `pf_setup_kv` (a sibling slice), never this part.
pub const PFP_PGT: usize = 2;
/// The visibility-row (mask) build: the FMHA page-row prewrite of the opening
/// block. EMPTY by construction on the batch prefill lane (the prewrite gate
/// needs `dec_shaped`, i.e. one row per run), where the same build runs per
/// (layer, sub-chunk) inside `attn`; reads 0.000 there.
pub const PFP_MASK: usize = 3;
/// The rest of the opening `block_prologue`: the run/kvq checks, the sharding and
/// graph gates, the capture-limit gate and the graph epoch gate.
pub const PFP_BLOCK: usize = 4;
/// No pf_prologue part: the windows that make up `pfp_rem_ms` (the engine
/// prologue's own host statements before and after the opening block_prologue).
pub const PFP_NONE: u8 = u8::MAX;
/// The ep split (same switch, fields appended after `pfp_rem_ms`; round three):
/// four host-wall parts of the DeepEP seam. The unit is the ep CYCLE,
/// `ep + plan + expert`, because the rendezvous does not end at the plan mark --
/// it resumes at the chain exit -- so a split that named only the two `ep`
/// windows would leave the chain, the one part that is real device work, outside
/// the table. The four parts are windows INSIDE `ep`, so `ep_ms`, `plan_ms`,
/// `expert_ms` and every stage keep their exact readings: a second
/// classification, never a re-tag, and never an additional stage.
pub const N_EP_PARTS: usize = 4;
/// ep-split part names, in line order (disp_issue, disp_wait, comb_issue,
/// comb_wait).
pub const EP_PART_NAMES: [&str; N_EP_PARTS] =
    ["disp_issue", "disp_wait", "comb_issue", "comb_wait"];
/// Index of `ep` inside `parts_ns` (the other split's family, which this split
/// classifies): the two DeepEP seam windows whose sum is `ep_ms`.
pub const PART_EP: usize = ST_EP - ST_FFN;
/// The dispatch issue: the host path that submits the dispatch -- the hook entry
/// (device switch, guards), the input pack, the routing upload and the
/// fixed-receive zeroing -- from the hook's first statement to the dispatch C ABI
/// entry. HOST time: the copies it issues retire inside `EP_DISP_WAIT`, because
/// the side stream is only released after the last of them.
pub const EP_DISP_ISSUE: usize = 0;
/// The blocking wait for arrival: the one `deep_ep_dispatch` C ABI call (issue
/// and receive poll fused in one entry point) plus the side-stream ordering and
/// the receive-ready stamp (S8). HOST wait: the host is blocked until the
/// rendezvous delivers this rank's rows, and the dispatch kernel plus the
/// staging copies it waits for ride inside this window (see the module doc for
/// why they are not separable here).
pub const EP_DISP_WAIT: usize = 1;
/// The combine issue: the chain exit's per-run gate reduction, the row-out pack
/// and the combine C ABI call (the inline notify plus the combine launch), from
/// the chain's return to the ABI's return. HOST time.
pub const EP_COMB_ISSUE: usize = 2;
/// The combine wait: the side-stream completion event and the combine-ready stamp
/// (S10). HOST wait; the combine kernel's device time rides inside this window.
pub const EP_COMB_WAIT: usize = 3;
/// The ep-RESIDUAL split (separate switch `IG_PREFILL_EP_WINDOWS`, default
/// off; round five): NINE DEVICE windows that tile the two `ep` windows, so
/// that `ep_rem` -- the residual the four host brackets above leave behind --
/// is NAMED instead of inferred. The marks are ordinary timing events on the
/// forward's own stream (no new stream, no synchronisation, no D2H), and the
/// four bracketed windows reuse the exact boundaries of the four host brackets,
/// which is what makes `device - host` per window the lag delta of that interval
/// (an identity).
///
/// The windows, in `EP_WINDOW_NAMES` order, each opened by one mark:
///   a_entry     phase_a end -> hook entry (the `layer_moe` prologue). No host
///               bracket: whatever device time is here is device work.
///   ctrl        the NEGATIVE CONTROL: two adjacent marks with no enqueue
///               between them, so the reading must be the event-record floor
///               (~1 us/layer), never a window. A reading above the bar voids
///               the run instead of being explained away.
///   disp_issue  hook entry -> dispatch C ABI entry, the same interval as the
///               `disp_issue` host bracket.
///   disp_wait   dispatch C ABI entry -> the side-stream completion wait,
///               the same interval as the `disp_wait` host bracket.
///   a_tail      the dispatch wait's close -> the plan mark (receive unpack,
///               remap, the chain preamble). No host bracket.
///   b_lead      the chain-exit mark -> the combine issue (the per-run gate
///               reduction and the hook return). No host bracket.
///   comb_issue  combine issue -> the combine C ABI's return, the same interval
///               as the `comb_issue` host bracket.
///   comb_wait   the combine ABI's return -> the combine completion wait, the
///               same interval as the `comb_wait` host bracket.
///   b_tail      the combine wait's close -> the layer-tail mark (the post-combine
///               unpack, the block-level add, the hook return). No host bracket.
/// `ep_rem = sum(device) - sum(the four host brackets)` by construction, so the
/// split closes against `ep_rem` with a reported `rem` that must stay inside the
/// 0.010 ms bar; a `rem` outside it means the marks did not tile the windows
/// (a branch of the hook that did not run, a lane without the brackets), which
/// is reported as `refused=`/`tile_ms=` instead of being hidden.
pub const PREFILL_EP_WINDOW_SWITCH: &str = "IG_PREFILL_EP_WINDOWS";
/// The per-forward line of the ep-residual split. Deliberately not a suffix of
/// `PREFILL_STAGE_LINE`, so a lease grep for one group can never pick up the
/// other.
pub const PREFILL_EP_WINDOW_LINE: &str = "PREFLOW_EP_WINDOW";
/// The once-per-process arming witness of the ep-residual split (proof the
/// sub-switch was read as armed even if the run dies before a forward closes).
pub const PREFILL_EP_WINDOW_ARMED_LINE: &str = "PREFLOW_EP_WINDOW_ARMED";
/// Number of device windows the ep-residual split reads.
pub const N_EP_WINDOWS: usize = 9;
/// The ep-residual window names, in line order (`w0_ms` .. `w8_ms`).
pub const EP_WINDOW_NAMES: [&str; N_EP_WINDOWS] = [
    "a_entry",
    "ctrl",
    "disp_issue",
    "disp_wait",
    "a_tail",
    "b_lead",
    "comb_issue",
    "comb_wait",
    "b_tail",
];
/// `a_entry`: phase_a end -> hook entry. Opened by the phase_a-end `ST_EP` mark.
pub const EPW_A_ENTRY: usize = 0;
/// `ctrl`: the known-zero negative control window (two adjacent marks).
pub const EPW_CTRL: usize = 1;
/// `disp_issue`: hook entry -> dispatch C ABI entry (bracket-aligned).
pub const EPW_DISP_ISSUE: usize = 2;
/// `disp_wait`: dispatch C ABI entry -> the dispatch completion wait.
pub const EPW_DISP_WAIT: usize = 3;
/// `a_tail`: the dispatch wait's close -> the plan mark.
pub const EPW_A_TAIL: usize = 4;
/// `b_lead`: the chain-exit mark -> the combine issue.
pub const EPW_B_LEAD: usize = 5;
/// `comb_issue`: combine issue -> the combine C ABI's return (bracket-aligned).
pub const EPW_COMB_ISSUE: usize = 6;
/// `comb_wait`: the combine C ABI's return -> the combine completion wait.
pub const EPW_COMB_WAIT: usize = 7;
/// `b_tail`: the combine wait's close -> the layer-tail mark.
pub const EPW_B_TAIL: usize = 8;
/// The pgt split (same switch, fields appended after `ep_rem_ms`; round four):
/// four parts INSIDE the `pfp_pgt` part, which is itself inside the
/// `pf_prologue` slice. They are a further classification of windows that stay
/// charged to `pfp_pgt`, never a re-tag, so `pfp_pgt_ms` and every field above
/// it keep their exact readings.
pub const N_PGT_PARTS: usize = 4;
/// pgt-split part names, in line order (grow, prep, sl_bt, dense_bt).
pub const PGT_PART_NAMES: [&str; N_PGT_PARTS] = ["grow", "prep", "sl_bt", "dense_bt"];
/// The dense page-table grow: the per-run `dense_emit_block` loop that pushes the
/// sequence's table to `(pos_tail + 1) / min_ratio`. HOST, one emit per
/// `min_ratio` rows of the run, and the SAME total over the eight unmerged
/// forwards as in the merged one.
pub const PGT_GROW: usize = 0;
/// The comp5b step preparation: the `kv_lens` / `cached` / `slots_bt` vectors
/// and `Comp5bCtx::prepare_step` (per-ratio sequence offsets, cached and kv
/// lens, compressed position ids, compressed mask and five uploads per ratio).
/// HOST build plus H2D, linear in the block's new compressed rows.
pub const PGT_PREP: usize = 1;
/// The sliding-window block table upload (`upload_sliding_bt`): one full
/// `[max_seq, mb]` i32 build plus H2D per ratio. Sized by the LANE'S CAPACITY,
/// not by the rows of the forward.
pub const PGT_SL_BT: usize = 2;
/// The dense block table upload (`upload_dense_bt`): the per-run block-list
/// gather plus one full `[max_seq, bt_cap]` i32 build and its H2D. Sized by the
/// lane's capacity, not by the rows of the forward.
pub const PGT_DENSE_BT: usize = 3;
/// No pgt part: the window that carries the `comp5b_ensure` mount or rebuild
/// between the grow and the preparation (plus the marks' own edges and the
/// closing cut of the pgt window). It is what `pgt_rem_ms` reports, and on a
/// lane whose geometry is already mounted it reads ~0.
pub const PGT_NONE: u8 = u8::MAX;
/// The ffn split (same switch, fields appended after `pgt_rem_ms`; round four):
/// five parts INSIDE the `ffn` part of `other`, delimited by four marks per
/// layer. They are a further classification of windows that stay charged to
/// `ST_FFN`, never a re-tag, so `ffn_ms` and every field above it keep their
/// exact readings.
pub const N_FFN_PARTS: usize = 5;
/// ffn-split part names, in line order (hc, norm, router, route, shexp).
pub const FFN_PART_NAMES: [&str; N_FFN_PARTS] = ["hc", "norm", "router", "route", "shexp"];
/// The mHC pre half of the ffn layer input (`mhc_fuse_pre` on the fused lane,
/// the five-launch group otherwise), plus the `ffn_pre` dump and the `evD`
/// record. ONE launch group: the gather, the control GEMM, the bf16 mirror, the
/// pre-norm and the mix inside it are not separable by an event chain.
pub const FFN_HC: usize = 0;
/// The ffn rms norm on the hc layer input (`unpack_rms_norm` on this lane).
pub const FFN_NORM: usize = 1;
/// The router GEMM (`matmul_f32`: fp32 weights, fp32 accumulation, no tensor
/// core on the batch lane).
pub const FFN_ROUTER: usize = 2;
/// The route selection: `hash_topk` / `router_select_bias_at` on the
/// device-route lane plus the engine's counter loops; on a host-seam lane the
/// same window also carries the blocking D2H issue.
pub const FFN_ROUTE: usize = 3;
/// The shared expert and the seam that overlaps it: the split hook's pre half
/// when armed, gate/up, swiglu, down, the (empty on the device-route lane) seam
/// harvest, the S13a-2 read block and the `S2F_TAIL` host lap.
pub const FFN_SHEXP: usize = 4;
/// No ffn part: the window that makes up `ffn_rem_ms` (on the batch prefill
/// lane the marks tile the window, so the remainder is the cut rounding).
pub const FFN_NONE: u8 = u8::MAX;
/// Index of `ffn` inside `parts_ns` (the other split's family this split
/// classifies): the window whose sum is `ffn_ms`. `parts_ns` is indexed from
/// `ST_FFN` (ffn, ep, ltail), so `ffn` is its first entry; the test pins the
/// relation instead of repeating the subtraction in a const (clippy eq_op).
pub const PART_FFN: usize = 0;
/// Tag names, indexed by the ST_* constants.
pub const TAG_NAMES: [&str; N_TAGS] = [
    "plan", "expert", "attn", "dense", "kv", "other", "ffn", "ep", "ltail", "seam", "unrope",
    "prologue_final",
];

/// The caliber note the per-forward line carries, so a lease log states what
/// the numbers are instead of only how large they are.
pub const PREFILL_STAGE_NOTE: &str = "event-based CUDA timestamps at the batch prefill block's stage boundaries; switch IG_PREFILL_STAGE_PROFILE, default off; plan+expert+attn+dense+kv+other == total by construction, other is the residual (ffn front, layer tail, head, host seams); the other split appends ffn_ms (the ffn front: hc-pre + ffn norm + router + route selection + shared expert + the route seam into the MoE block), ep_ms (the DeepEP seams around the local expert chain: the hook entry + dispatch issue/wait before the plan and the combine + block add after the chain) and ltail_ms (the layer tail phase_c), all three nested inside other_ms (other_ms is still total_ms minus the five named stages, so its reading is unchanged and the parts are never counted twice) and other_rest_ms = other_ms - ffn - ep - ltail computed at print time (saturated: on the batch prefill lane this is seam + unrope + prologue_final plus the re-tiling rounding, and on a lane that arms no part mark it is those windows unnamed), so ffn+ep+ltail+other_rest == other by construction; the other-rest split appends seam_ms (the per-run run-end windows, one per layer-run), unrope_ms (the block-wide un-rope, one launch per layer) and prologue_final_ms (the chain's opening window: phase_prologue + the first block_prologue with setup_kv/setup_weights nested inside, read them against this field and never add them to it; plus the layer's post-run-loop window up to the attention back half), nested inside other_rest_ms, and other_rest_rem_ms = other_rest - seam - unrope - prologue_final computed at print time (saturated: expected 0.000 on the batch prefill lane, because the forward's true close after the last ltail mark is outside this event chain and belongs to the section group's head/close/tail_rest), so seam+unrope+prologue_final+other_rest_rem == other_rest by construction up to the documented 1 percent; the kv split appends kv_store_ms (the page write/quantize: one dsv4_kv_store_block launch per run), kv_mirror_ms (the bf16 page-row mirror: the paged_kv_store_bf16 loop, near-empty when the FMHA pool is not mounted) and ring_push_ms (the wrap-aware copy_d2d loop into the per-sequence SWA ring), which are a SECOND classification of windows that stay charged to kv_ms (so kv_ms keeps its reading), and kv_rest_ms = kv - kv_store - kv_mirror - ring_push computed at print time (saturated: the compressor/indexer recursion window plus the cut rounding), so kv_store+kv_mirror+ring_push+kv_rest == kv by construction; the per-token fallback run is charged to attn as a whole, so the four kv fields read 0 there; the prologue_final split appends pf_prologue_ms (the chain's opening window without the setup_kv spans: phase_prologue + the first block_prologue + the host statements up to the first dense mark, the first dense window itself being dense_ms), pf_setup_kv_ms (the paged-KV pool ensure and the per-sequence slot resolve, two windows per forward inside phase_prologue) and pf_final_ms (the per-layer post-run-loop final seams: the route-engine accounting, the token profiler mark and the aux ev1 record, one window per layer), a SECOND classification of the prologue_final windows that stay charged to prologue_final (so its reading is unchanged) with pf_rem_ms = prologue_final - prologue - setup_kv - final computed at print time (saturated: 0.000 on the batch prefill lane, where every prologue_final window carries one of the three slices), so pf_prologue+pf_setup_kv+pf_final+pf_rem == prologue_final by construction up to the documented 1 percent; the same switch also prints two companion slices that are NOT prologue_final parts and must never be added to it: pf_setup_w_ms (the first layer's expert-weight slab resolution, the host weight store's first read, which runs inside the first layer's MoE call and is charged to the window that encloses it -- the ffn front on the host-MoE lane, the plan window inside the device hook -- so read it against that window) and pf_first_dense_ms (the forward's first dense window, the layer-0 layer-entry dense mark, charged to dense_ms), each latched once per forward and checked against the window it slices (pf_setup_w <= other, pf_first_dense <= dense); the pf_prologue split appends pfp_stage_ms (the token/position staging: the four upload_table calls of the opening block's head, one window each -- H2D bound on the per-upload path, host-staging bound on the batched-upload lane where the transfer retires at the block close), pfp_embed_ms (the head's device work between the token upload and the slot upload: the q8_0 embedding launch and the t x n_hc hc-pool copy_d2d rebuild, launch bound; with IG_PREFILL_HC_SEED_ROWS=1 that rebuild is ONE mhc_pool_seed launch, the copy_d2d issues are gone and the PREFILL_HC_SEED_ROWS_FOLD line names the block shape, while the slot table's one upload sits in the preceding staging window in BOTH arms so the two arms are charged identically), pfp_pgt_ms (the page-table/slot-table work of the opening block: the dense grow, the comp5b step preparation and the two block-table uploads; the stable-slot resolve is pf_setup_kv, never this part), pfp_mask_ms (the visibility-row/mask build: the FMHA page-row prewrite, EMPTY by construction on the batch prefill lane because the prewrite gate needs dec_shaped, so the same build runs per layer inside attn and this reads 0.000) and pfp_block_ms (the rest of the opening block_prologue: the run/kvq checks and the sharding/graph/epoch gates), a further classification of the pf_prologue windows that stays charged to pf_prologue (so its reading is unchanged) with pfp_rem_ms = pf_prologue - stage - embed - pgt - mask - block computed at print time (saturated: the engine prologue's own host statements before and after the opening block_prologue), so stage+embed+pgt+mask+block+pfp_rem == pf_prologue by construction up to the documented 1 percent; the parts are latched to the chain's opening window (the recorder stops at the first dense mark), so a multi-block forward cannot charge a later block's prologue to it; the pgt split appends pgt_grow_ms (the dense page-table grow: one dense_emit_block per min_ratio rows of the run, a host free-stack pop plus a page-table push per emitted block), pgt_prep_ms (the comp5b step preparation: the kv_lens/cached/slots_bt vectors plus prepare_step's per-ratio offsets, cached and kv lens, compressed position ids, compressed mask and five uploads per ratio), pgt_sl_bt_ms (the sliding-window block table upload: one full [max_seq, mb] i32 build plus H2D per ratio) and pgt_dense_bt_ms (the dense block table upload: the per-run block-list gather plus one full [max_seq, bt_cap] i32 build and its H2D), a FOURTH classification of the windows that stay charged to pfp_pgt (so pfp_pgt_ms keeps its reading) with pgt_rem_ms = pfp_pgt - grow - prep - sl_bt - dense_bt computed at print time (saturated: the comp5b_ensure mount or rebuild between the grow and the preparation plus the cut edges, ~0 on a lane whose geometry is already mounted), so pgt_grow+pgt_prep+pgt_sl_bt+pgt_dense_bt+pgt_rem == pfp_pgt by construction up to the documented 1 percent; grow is linear in the block's rows and covers the same total over the eight unmerged forwards as in the merged one, prep is linear in the block's new compressed rows ((pos_tail+1)/r - pos0/r), and sl_bt/dense_bt are sized by the lane's capacity (max_seq x the per-ratio window / row capacity) and not by the rows of the forward, so a merged lane's pgt reading is only interpretable through these five fields together with the summary's forwards count, which is what divides the one-time remainder";

type Res<T> = std::result::Result<T, String>;

/// Pure value contract of IG_PREFILL_STAGE_PROFILE (unit-testable, no device).
///
/// Ok(false) = off (unset / "" / "0"), Ok(true) = armed, Err = outside the
/// contract (never clamped, never silently off).
pub fn parse_switch(value: Option<&str>) -> Res<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!(
            "{PREFILL_STAGE_REFUSED}: {PREFILL_STAGE_SWITCH}={other} is not one of 0/1 (unset and \
             the empty string keep the batch prefill path byte for byte; 1 arms the event-based \
             stage timing; no clamping and no silent fallback)"
        )),
    }
}

/// The raw switch value, read once per process.
fn raw() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(PREFILL_STAGE_SWITCH).ok())
        .clone()
}

/// Cached latch: true only when the switch is armed. A typo is returned as the
/// named refusal (the caller propagates it) instead of reading as "off".
pub fn on() -> Res<bool> {
    static V: OnceLock<Res<bool>> = OnceLock::new();
    V.get_or_init(|| parse_switch(raw().as_deref())).clone()
}

/// The hot-path form: one cached bool load. The refusal path goes through
/// on() at the forward entry, before any mark can run.
#[inline]
fn fast_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| on().unwrap_or(false))
}

/// Forward shape from the per-sequence token counts, without allocating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// No sequence.
    Empty,
    /// One token per sequence (the decode step).
    Decode,
    /// Every sequence carries more than one token (the merged prefill or a
    /// per-sequence prefill chunk).
    Prefill,
    /// Both kinds in one block (the driver can stage a decode row next to a
    /// prefill chunk): not measured, and not a section boundary.
    Mixed,
}

/// Classify a forward from its per-sequence token counts. Agrees with
/// prefill_witness::phase_of on every shape (the cross-module test pins it).
pub fn classify<I: Iterator<Item = usize>>(lens: I) -> (Shape, usize) {
    let mut n = 0usize;
    let mut all_one = true;
    let mut all_multi = true;
    for l in lens {
        n += 1;
        all_one &= l == 1;
        all_multi &= l > 1;
    }
    let shape = if n == 0 {
        Shape::Empty
    } else if all_one {
        Shape::Decode
    } else if all_multi {
        Shape::Prefill
    } else {
        Shape::Mixed
    };
    (shape, n)
}

fn us_to_ns(us: f64) -> u64 {
    (us * 1e3).round().max(0.0) as u64
}

/// One prefill forward's decomposition. All values are nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillStageStep {
    /// Sequences in the forward (n).
    pub n_seq: u32,
    /// The five named stage sums, in TAG_NAMES order (plan..kv).
    pub stage_ns: [u64; N_NAMED],
    /// The residual (see the module doc).
    pub other_ns: u64,
    /// The three other-split parts, in [`PART_NAMES`] order (ffn, ep, ltail).
    /// They are NESTED inside `other_ns`: other is still total minus the five
    /// named stages, so a run's other_ms keeps its pre-split reading and these
    /// three are never added to it twice.
    pub parts_ns: [u64; N_PARTS],
    /// The three other-rest-split parts, in [`REST_PART_NAMES`] order (seam,
    /// unrope, prologue_final). NESTED inside `other_rest_ns`, which is itself
    /// nested inside `other_ns`.
    pub rest_parts_ns: [u64; N_REST_PARTS],
    /// The three kv-split parts, in [`KV_PART_NAMES`] order (store, mirror,
    /// ring_push). They are a second classification of windows whose primary
    /// tag is `kv`, so they are NESTED inside `stage_ns[ST_KV]` and are never
    /// added to it.
    pub kv_parts_ns: [u64; N_KV_PARTS],
    /// The three prologue_final-split parts, in [`PF_PART_NAMES`] order
    /// (prologue, setup_kv, final). A second classification of the `ST_PF`
    /// windows, so they are NESTED inside `rest_parts_ns[REST_PF]` and are
    /// never added to it.
    pub pf_parts_ns: [u64; N_PF_PARTS],
    /// The two companion slices, in [`SL_NAMES`] order (setup_w, first_dense).
    /// Each one is a window that KEEPS its primary tag, so these are not parts
    /// of any family: they are read against the window they slice
    /// (`setup_w <= other`, `first_dense <= dense`) and must never be added to
    /// the prologue_final block.
    pub sl_ns: [u64; N_SL],
    /// The five pf_prologue-split parts, in [`PFP_PART_NAMES`] order (stage,
    /// embed, pgt, mask, block). A further classification of the windows whose
    /// primary tag is `ST_PF` and whose primary slice is `PF_PROLOGUE`, so they
    /// are NESTED inside `pf_parts_ns[PF_PROLOGUE]` and are never added to it.
    pub pfp_parts_ns: [u64; N_PFP_PARTS],
    /// The four ep-split parts, in [`EP_PART_NAMES`] order (disp_issue,
    /// disp_wait, comb_issue, comb_wait). HOST-WALL brackets (no CUDA event) that
    /// lie INSIDE the `ep` window, so they are NESTED inside
    /// `parts_ns[PART_EP]` and are never added to it. The chain term of the same
    /// tiling is not a field: it is the two named stages `plan_ns + expert_ns`.
    pub ep_parts_ns: [u64; N_EP_PARTS],
    /// The four pgt-split parts, in [`PGT_PART_NAMES`] order (grow, prep,
    /// sl_bt, dense_bt). A further classification of the windows whose primary
    /// tag is `ST_PF`, whose primary slice is `PF_PROLOGUE` and whose
    /// pf_prologue part is `PFP_PGT`, so they are NESTED inside
    /// `pfp_parts_ns[PFP_PGT]` and are never added to it.
    pub pgt_parts_ns: [u64; N_PGT_PARTS],
    /// The five ffn-split parts, in [`FFN_PART_NAMES`] order (hc, norm, router,
    /// route, shexp). A further classification of the windows whose primary tag
    /// is `ST_FFN`, so they are NESTED inside `parts_ns[PART_FFN]` and are
    /// never added to it.
    pub ffn_parts_ns: [u64; N_FFN_PARTS],
    /// First-to-last event delta.
    pub total_ns: u64,
    /// Layer entries seen.
    pub layers: u32,
    /// Events recorded (one per mark).
    pub marks: u32,
    /// Windows whose elapsed read failed (0 = a valid reading).
    pub bad: u32,
}

impl PrefillStageStep {
    /// Pure accounting shared by the reader and the tests: the five named
    /// stages come from the recorded windows and other is the residual, so the
    /// six fields always add up to total_ns. The `other` windows themselves are
    /// deliberately not summed: they exist to CLOSE the preceding stage window
    /// at the right boundary, and the residual is the only definition that
    /// stays additive under per-window rounding.
    pub fn account(
        n_seq: u32,
        stage_ns: [u64; N_NAMED],
        total_ns: u64,
        layers: u32,
        marks: u32,
        bad: u32,
    ) -> Self {
        let named: u64 = stage_ns.iter().sum();
        Self {
            n_seq,
            stage_ns,
            other_ns: total_ns.saturating_sub(named),
            parts_ns: [0; N_PARTS],
            rest_parts_ns: [0; N_REST_PARTS],
            kv_parts_ns: [0; N_KV_PARTS],
            pf_parts_ns: [0; N_PF_PARTS],
            sl_ns: [0; N_SL],
            pfp_parts_ns: [0; N_PFP_PARTS],
            ep_parts_ns: [0; N_EP_PARTS],
            pgt_parts_ns: [0; N_PGT_PARTS],
            ffn_parts_ns: [0; N_FFN_PARTS],
            total_ns,
            layers,
            marks,
            bad,
        }
    }

    /// Attach the three other-split parts. The reader calls this with the same
    /// windows it summed the named stages from, so the parts and the residual
    /// are slices of one event chain; a caller that does not (a unit test, a
    /// lane without the split marks) keeps zeros and other_rest == other.
    pub fn with_parts(mut self, parts_ns: [u64; N_PARTS]) -> Self {
        self.parts_ns = parts_ns;
        self
    }

    /// Attach the three other-rest-split parts. Same rule as [`Self::with_parts`]:
    /// the reader passes windows from the same event chain, and a caller that
    /// does not keeps zeros and other_rest_rem == other_rest.
    pub fn with_rest_parts(mut self, rest_parts_ns: [u64; N_REST_PARTS]) -> Self {
        self.rest_parts_ns = rest_parts_ns;
        self
    }

    /// Attach the three kv-split parts. They were summed from the SAME window
    /// deltas as `stage_ns[ST_KV]`, so their sum can never exceed kv; a caller
    /// that passes nothing keeps zeros and kv_rest == kv.
    pub fn with_kv_parts(mut self, kv_parts_ns: [u64; N_KV_PARTS]) -> Self {
        self.kv_parts_ns = kv_parts_ns;
        self
    }

    /// Attach the three prologue_final-split parts. Same rule as
    /// [`Self::with_rest_parts`]: the reader passes windows of the SAME event
    /// chain it summed `prologue_final` from, so the slices can never exceed
    /// the field; a caller that passes nothing keeps zeros and
    /// `pf_rem == prologue_final`.
    pub fn with_pf_parts(mut self, pf_parts_ns: [u64; N_PF_PARTS]) -> Self {
        self.pf_parts_ns = pf_parts_ns;
        self
    }

    /// Attach the two companion slices. They are measured windows of the same
    /// chain but they are NOT prologue_final parts: they keep their primary tag,
    /// so they never enter the PF sum (see [`SL_NAMES`]).
    pub fn with_slices(mut self, sl_ns: [u64; N_SL]) -> Self {
        self.sl_ns = sl_ns;
        self
    }

    /// Attach the five pf_prologue-split parts. Same rule as
    /// [`Self::with_pf_parts`]: the reader passes windows of the SAME event chain
    /// it summed `pf_prologue` from, so the parts can never exceed that slice; a
    /// caller that passes nothing keeps zeros and `pfp_rem == pf_prologue`.
    pub fn with_pfp_parts(mut self, pfp_parts_ns: [u64; N_PFP_PARTS]) -> Self {
        self.pfp_parts_ns = pfp_parts_ns;
        self
    }

    /// Attach the four ep-split parts. They are host-wall brackets inside the
    /// `ep` window, i.e. inside `parts_ns[PART_EP]`, so their sum must fit
    /// there; a caller that passes nothing keeps zeros and `ep_rem == ep`, which
    /// is exactly what a lane without the brackets (the host-MoE hook, the split
    /// pre/post pair, the decode step) reads.
    pub fn with_ep_parts(mut self, ep_parts_ns: [u64; N_EP_PARTS]) -> Self {
        self.ep_parts_ns = ep_parts_ns;
        self
    }

    /// Attach the four pgt-split parts. Same rule as [`Self::with_pfp_parts`]:
    /// the reader passes windows of the SAME event chain it summed `pfp_pgt`
    /// from, so the parts can never exceed that part; a caller that passes
    /// nothing keeps zeros and `pgt_rem == pfp_pgt`, which is exactly what a
    /// lane whose kernel has no marks (or an older binary) reads.
    pub fn with_pgt_parts(mut self, pgt_parts_ns: [u64; N_PGT_PARTS]) -> Self {
        self.pgt_parts_ns = pgt_parts_ns;
        self
    }

    /// Attach the five ffn-split parts. Same rule as [`Self::with_parts`]: the
    /// reader passes windows of the SAME event chain it summed `ffn` from, so
    /// the parts can never exceed that part; a caller that passes nothing keeps
    /// zeros and `ffn_rem == ffn`, which is exactly what a lane without the ffn
    /// marks (or an older binary) reads.
    pub fn with_ffn_parts(mut self, ffn_parts_ns: [u64; N_FFN_PARTS]) -> Self {
        self.ffn_parts_ns = ffn_parts_ns;
        self
    }

    /// Sum of the five named stages.
    pub fn named_ns(&self) -> u64 {
        self.stage_ns.iter().sum()
    }

    /// Sum of the three other-split parts (nested inside `other_ns`).
    pub fn parts_sum_ns(&self) -> u64 {
        self.parts_ns
            .iter()
            .fold(0u64, |acc, v| acc.saturating_add(*v))
    }

    /// Sum of the three other-rest-split parts (nested inside `other_rest_ns`).
    pub fn rest_parts_sum_ns(&self) -> u64 {
        self.rest_parts_ns
            .iter()
            .fold(0u64, |acc, v| acc.saturating_add(*v))
    }

    /// Sum of the three kv-split parts (nested inside kv, never a stage).
    pub fn kv_parts_sum_ns(&self) -> u64 {
        self.kv_parts_ns
            .iter()
            .fold(0u64, |acc, v| acc.saturating_add(*v))
    }

    /// The kv window itself (a named stage, indexed by `ST_KV`).
    pub fn kv_ns(&self) -> u64 {
        self.stage_ns[ST_KV]
    }

    /// The part of `other_ns` that the other split does not name: on the batch
    /// prefill lane the three other-rest parts tile it, so this is the
    /// re-tiling rounding. Computed at print time and saturated, never stored,
    /// so ffn + ep + ltail + other_rest == other by construction (the check a
    /// reader can run on any line; see [`Self::other_closes`]).
    pub fn other_rest_ns(&self) -> u64 {
        self.other_ns.saturating_sub(self.parts_sum_ns())
    }

    /// The part of `other_rest_ns` that the other-rest split does not name.
    /// Computed at print time and saturated, never stored. On the batch prefill
    /// lane it reads 0 because the three parts are every window the event chain
    /// charges to other; on a lane that arms no part mark it carries the whole
    /// segment, exactly like other_rest did before this split.
    pub fn other_rest_rem_ns(&self) -> u64 {
        self.other_rest_ns().saturating_sub(self.rest_parts_sum_ns())
    }

    /// The part of kv that the kv split does not name: the compressor/indexer
    /// recursion window plus the cut rounding. Computed at print time and
    /// saturated, never stored.
    pub fn kv_rest_ns(&self) -> u64 {
        self.kv_ns().saturating_sub(self.kv_parts_sum_ns())
    }

    /// The line's own closure check for the other split: the three parts plus
    /// the computed residual must equal `other_ns`. True by construction on a
    /// real reading, and the property a parser asserts instead of trusting the
    /// subtraction.
    pub fn other_closes(&self) -> bool {
        self.parts_sum_ns()
            .saturating_add(self.other_rest_ns())
            == self.other_ns
    }

    /// The documented tolerance of the other-rest split: 1 percent of the
    /// segment, the same bar [`PrefillSectionLine::additivity_within_tolerance`]
    /// uses. It covers the two effects that are not a window sum: the added cuts
    /// re-round one `cudaEventElapsedTime` delta each (~0.5 us), and `other`
    /// itself is a residual of one total delta minus five window sums, so its
    /// own rounding can put the three parts a few us above the segment.
    pub fn rest_tolerance_ns(&self) -> u64 {
        self.other_rest_ns() / 100
    }

    /// The closure check for the other-rest split. Exact when the parts fit
    /// inside `other_rest` (the saturating residual then absorbs everything);
    /// when they exceed it, the excess must stay inside
    /// [`Self::rest_tolerance_ns`] -- a larger excess means a part mark landed
    /// on a window that was charged to a named stage, i.e. a real defect.
    pub fn rest_closes(&self) -> bool {
        let sum = self.rest_parts_sum_ns();
        let seg = self.other_rest_ns();
        sum.saturating_add(self.other_rest_rem_ns()) == seg
            || (sum > seg && sum - seg <= self.rest_tolerance_ns())
    }

    /// The kv split's closure check: the three parts plus the computed residual
    /// must equal kv. Exact by construction (the parts are three of kv's four
    /// windows, summed from the same deltas), so a false reading here can only
    /// come from a part counted twice.
    pub fn kv_closes(&self) -> bool {
        self.kv_parts_sum_ns()
            .saturating_add(self.kv_rest_ns())
            == self.kv_ns()
    }

    /// Sum of the three prologue_final-split slices (nested inside
    /// `prologue_final`, never a segment of their own).
    pub fn pf_parts_sum_ns(&self) -> u64 {
        self.pf_parts_ns
            .iter()
            .fold(0u64, |acc, v| acc.saturating_add(*v))
    }

    /// The prologue_final window itself (a rest part, not a named stage): the
    /// field the prologue_final split slices.
    pub fn pf_ns(&self) -> u64 {
        self.rest_parts_ns[REST_PF]
    }

    /// The part of `prologue_final` that the split does not name. Computed at
    /// print time and saturated, never stored. On the batch prefill lane every
    /// prologue_final window carries one of the three slices, so it reads 0;
    /// on a lane that arms no slice mark it carries the whole field, exactly
    /// like `prologue_final_ms` did before this split.
    pub fn pf_rem_ns(&self) -> u64 {
        self.pf_ns().saturating_sub(self.pf_parts_sum_ns())
    }

    /// The documented tolerance of the prologue_final split: 1 percent of the
    /// field, the same bar the other-rest split uses. The slices are windows of
    /// one event chain, so the identity is exact by construction; the tolerance
    /// covers the re-rounding each added cut charges (~0.5 us per
    /// `cudaEventElapsedTime` delta) and nothing else.
    pub fn pf_tolerance_ns(&self) -> u64 {
        self.pf_ns() / 100
    }

    /// The closure check for the prologue_final split: the three slices plus
    /// the computed residual must equal `prologue_final`. A slice sum ABOVE the
    /// field means a slice mark landed on a window that prologue_final does not
    /// own, i.e. a real defect -- reported, never hidden, and only forgiven
    /// inside [`Self::pf_tolerance_ns`].
    pub fn pf_closes(&self) -> bool {
        let sum = self.pf_parts_sum_ns();
        let seg = self.pf_ns();
        sum.saturating_add(self.pf_rem_ns()) == seg
            || (sum > seg && sum - seg <= self.pf_tolerance_ns())
    }

    /// The companion-slice check. Neither slice is a prologue_final part: each
    /// is a window that keeps its primary tag, so the only invariant they owe is
    /// that they fit inside the window they slice -- `setup_w` inside `other`
    /// (the ffn front on the host-MoE lane, the plan window inside the device
    /// hook; both are charged to `other` on this lane) and `first_dense`
    /// inside `dense`. Vacuous zeros pass, which is what a lane without the
    /// slice marks reads.
    pub fn companions_close(&self) -> bool {
        self.sl_ns[SL_SETUP_W] <= self.other_ns
            && self.sl_ns[SL_FIRST_DENSE] <= self.stage_ns[ST_DENSE]
    }

    /// Sum of the five pf_prologue-split parts (nested inside `pf_prologue`,
    /// never a segment of their own).
    pub fn pfp_parts_sum_ns(&self) -> u64 {
        self.pfp_parts_ns
            .iter()
            .fold(0u64, |acc, v| acc.saturating_add(*v))
    }

    /// The `pf_prologue` slice itself (the field the pf_prologue split cuts).
    pub fn prologue_ns(&self) -> u64 {
        self.pf_parts_ns[PF_PROLOGUE]
    }

    /// The part of `pf_prologue` that the split does not name: the engine
    /// prologue's own host statements before and after the opening
    /// `block_prologue`. Computed at print time and saturated, never stored, so
    /// the five parts plus this remainder equal `prologue` by construction.
    pub fn pfp_rem_ns(&self) -> u64 {
        self.prologue_ns().saturating_sub(self.pfp_parts_sum_ns())
    }

    /// The documented tolerance of the pf_prologue split: 1 percent of the
    /// `pf_prologue` slice, the same bar the other splits use. The parts are
    /// windows of one event chain, so the identity is exact by construction; the
    /// tolerance covers the fifteen added cuts' re-rounding (~0.5 us per
    /// `cudaEventElapsedTime` delta) and their own event-record issue time.
    pub fn pfp_tolerance_ns(&self) -> u64 {
        self.prologue_ns() / 100
    }

    /// The closure check for the pf_prologue split: the five parts plus the
    /// computed residual must equal `pf_prologue`. A part sum ABOVE the slice
    /// means a part mark landed on a window `pf_prologue` does not own (e.g. a
    /// later block's prologue after the recorder's opening-window latch), i.e. a
    /// real defect -- reported, never hidden, and only forgiven inside
    /// [`Self::pfp_tolerance_ns`].
    pub fn pfp_closes(&self) -> bool {
        let sum = self.pfp_parts_sum_ns();
        let seg = self.prologue_ns();
        sum.saturating_add(self.pfp_rem_ns()) == seg
            || (sum > seg && sum - seg <= self.pfp_tolerance_ns())
    }

    /// The `ep` window itself (a part of `other`, not a named stage): the two
    /// DeepEP seam windows, i.e. the field the ep split cuts.
    pub fn ep_ns(&self) -> u64 {
        self.parts_ns[PART_EP]
    }

    /// Sum of the four measured ep-split parts (nested inside `ep`, never a
    /// segment of their own).
    pub fn ep_parts_sum_ns(&self) -> u64 {
        self.ep_parts_ns
            .iter()
            .fold(0u64, |acc, v| acc.saturating_add(*v))
    }

    /// The ep CYCLE: the rendezvous unit the split prices, `ep + plan + expert`
    /// i.e. from the end of `phase_a` through the local expert chain to the
    /// layer tail. Computed at print time from three existing fields, never
    /// stored, so it can never disagree with them.
    pub fn ep_cycle_ns(&self) -> u64 {
        self.ep_ns()
            .saturating_add(self.stage_ns[ST_PLAN])
            .saturating_add(self.stage_ns[ST_EXPERT])
    }

    /// The part of `ep` that the split does not name: the phase_a-end to
    /// hook-entry gap (the `layer_moe` prologue), the receive-ready to
    /// chain-entry span (the pre-notify, when armed, and the chain preamble up to
    /// the plan mark), the post-combine unpack and the block-level
    /// `ff_out = moe_blk + shared_out` add, plus the one-event re-rounding.
    /// Computed at print time and saturated, never stored. On a lane that arms no
    /// ep bracket it carries the whole window, exactly like `ep_ms` did before
    /// this split.
    pub fn ep_rem_ns(&self) -> u64 {
        self.ep_ns().saturating_sub(self.ep_parts_sum_ns())
    }

    /// The two host-wait parts of the split: the dispatch's arrival wait plus the
    /// combine's completion wait. This is the W side of the decode lane's wait-versus-kernel
    /// reading (`ep_disp_wait` against `layer_disp_kern_ns` on the decode lane);
    /// the K side of the same reading is the chain, i.e. `plan_ns + expert_ns`.
    pub fn ep_wait_ns(&self) -> u64 {
        self.ep_parts_ns[EP_DISP_WAIT]
            .saturating_add(self.ep_parts_ns[EP_COMB_WAIT])
    }

    /// The preregistered reading, stated once so a lease cannot paraphrase it:
    /// the wait DOMINATES when the two host waits are at least half of the `ep`
    /// window. True only for a reading that actually measured the brackets (a
    /// zero `ep` or a lane without them is not a verdict).
    pub fn ep_wait_dominates(&self) -> bool {
        let ep = self.ep_ns();
        ep > 0 && u128::from(self.ep_wait_ns()) * 2 >= u128::from(ep)
    }

    /// The documented tolerance of the ep split: 1 percent of `ep`, the same bar
    /// the other splits use. The four parts are host walls inside a stream window,
    /// so their sum can sit a few us above it when the two clock domains disagree
    /// (one `cudaEventRecord` of launch latency per window edge); that, and the
    /// printed-field rounding, is what the bar absorbs.
    pub fn ep_tolerance_ns(&self) -> u64 {
        self.ep_ns() / 100
    }

    /// The closure check for the ep split: the four parts plus the computed
    /// residual must equal `ep` -- equivalently, parts + `plan` + `expert` +
    /// residual == `ep_cycle`. A part sum ABOVE `ep` means a bracket landed
    /// outside the window it classifies (e.g. it was armed on the split pre hook,
    /// which runs inside `phase_a`), i.e. a real defect: reported, never hidden,
    /// and only forgiven inside [`Self::ep_tolerance_ns`].
    pub fn ep_closes(&self) -> bool {
        let sum = self.ep_parts_sum_ns();
        let seg = self.ep_ns();
        sum.saturating_add(self.ep_rem_ns()) == seg
            || (sum > seg && sum - seg <= self.ep_tolerance_ns())
    }

    /// The `pfp_pgt` part itself (a part of the pf_prologue split, not a stage):
    /// the page-table / slot-table window the pgt split cuts.
    pub fn pgt_ns(&self) -> u64 {
        self.pfp_parts_ns[PFP_PGT]
    }

    /// Sum of the four pgt-split parts (nested inside `pfp_pgt`, never a part of
    /// their own).
    pub fn pgt_parts_sum_ns(&self) -> u64 {
        self.pgt_parts_ns
            .iter()
            .fold(0u64, |acc, v| acc.saturating_add(*v))
    }

    /// The part of `pfp_pgt` that the split does not name: the `comp5b_ensure`
    /// mount or rebuild between the grow and the preparation, the marks' own
    /// event edges and the closing cut of the pgt window. Computed at print time
    /// and saturated, never stored, so the four parts plus this remainder equal
    /// `pfp_pgt` by construction. On a lane whose comp5b geometry is already
    /// mounted it reads ~0.
    pub fn pgt_rem_ns(&self) -> u64 {
        self.pgt_ns().saturating_sub(self.pgt_parts_sum_ns())
    }

    /// The documented tolerance of the pgt split: 1 percent of `pfp_pgt`, the
    /// same bar the other splits use. The parts are windows of one event chain,
    /// so the identity is exact by construction; the tolerance covers the five
    /// added cuts' re-rounding (~0.5 us per `cudaEventElapsedTime` delta) and
    /// their own event-record issue time (~1-2 us each).
    pub fn pgt_tolerance_ns(&self) -> u64 {
        self.pgt_ns() / 100
    }

    /// The closure check for the pgt split: the four parts plus the computed
    /// residual must equal `pfp_pgt`. A part sum ABOVE the part means a pgt mark
    /// was recorded on a window `pfp_pgt` does not own (the recorder refuses
    /// that by construction, so this is the belt to the guard's braces), i.e. a
    /// real defect: reported, never hidden, and only forgiven inside
    /// [`Self::pgt_tolerance_ns`].
    pub fn pgt_closes(&self) -> bool {
        let sum = self.pgt_parts_sum_ns();
        let seg = self.pgt_ns();
        sum.saturating_add(self.pgt_rem_ns()) == seg
            || (sum > seg && sum - seg <= self.pgt_tolerance_ns())
    }

    /// The `ffn` part itself (a part of the other split, not a stage): the window
    /// the ffn split cuts.
    pub fn ffn_ns(&self) -> u64 {
        self.parts_ns[PART_FFN]
    }

    /// Sum of the five ffn-split parts (nested inside `ffn`, never a part of
    /// their own).
    pub fn ffn_parts_sum_ns(&self) -> u64 {
        self.ffn_parts_ns
            .iter()
            .fold(0u64, |acc, v| acc.saturating_add(*v))
    }

    /// The part of `ffn` that the split does not name: the marks' own event
    /// edges and the closing cut of the window (plus, on a lane that arms no
    /// part mark, the whole window -- exactly what `ffn_ms` read before this
    /// split). Computed at print time and saturated, never stored, so the five
    /// parts plus this remainder equal `ffn` by construction.
    pub fn ffn_rem_ns(&self) -> u64 {
        self.ffn_ns().saturating_sub(self.ffn_parts_sum_ns())
    }

    /// The documented tolerance of the ffn split: 1 percent of `ffn`, the same
    /// bar the other splits use. The parts are windows of one event chain, so the
    /// identity is exact by construction; the tolerance covers the four added
    /// cuts' re-rounding (~0.5 us per `cudaEventElapsedTime` delta) and their own
    /// event-record issue time.
    pub fn ffn_tolerance_ns(&self) -> u64 {
        self.ffn_ns() / 100
    }

    /// The closure check for the ffn split: the five parts plus the computed
    /// remainder must equal `ffn`. A part sum ABOVE `ffn` means an ffn mark was
    /// recorded on a window the `ffn` tag does not own, i.e. a real defect:
    /// reported, never hidden, and only forgiven inside [`Self::ffn_tolerance_ns`].
    pub fn ffn_closes(&self) -> bool {
        let sum = self.ffn_parts_sum_ns();
        let seg = self.ffn_ns();
        sum.saturating_add(self.ffn_rem_ns()) == seg
            || (sum > seg && sum - seg <= self.ffn_tolerance_ns())
    }

    /// The preregistered router rule, stated once so a lease cannot paraphrase
    /// it: the fp32 router GEMM is the lever when it takes at least half of the
    /// `ffn` window. False for a reading that measured no ffn window (a zero
    /// `ffn` is not a verdict).
    pub fn ffn_router_dominates(&self) -> bool {
        let ffn = self.ffn_ns();
        ffn > 0 && u128::from(self.ffn_parts_ns[FFN_ROUTER]) * 2 >= u128::from(ffn)
    }

    /// The preregistered residual rule: the window is host/overlap bound when the
    /// unnamed remainder is at least half of it, i.e. when the marks cannot tile
    /// the window at all.
    pub fn ffn_rem_dominates(&self) -> bool {
        let ffn = self.ffn_ns();
        ffn > 0 && u128::from(self.ffn_rem_ns()) * 2 >= u128::from(ffn)
    }

    fn ms(ns: u64) -> f64 {
        ns as f64 / 1e6
    }

    /// The one line per prefill forward. The required fields come first, in
    /// the order the switch documents them; the trailing fields are the
    /// accounting a reader can check offline. The other split is appended
    /// AFTER `bad`, so every field an existing grep or parser reads keeps its
    /// exact position and text.
    pub fn line(&self) -> String {
        self.line_labelled(PREFILL_STAGE_LINE, PREFILL_STAGE_NOTE)
    }

    /// The warm forward's line: the SAME fields under the `PREFLOW_WARM_FORWARD`
    /// tag (measurement hygiene). Same bytes per field, different label and
    /// reading rule, so no existing grep for `PREFLOW_STAGE` can pick it up.
    pub fn warm_line(&self) -> String {
        self.line_labelled(PREFILL_WARM_LINE, PREFILL_WARM_NOTE)
    }

    fn line_labelled(&self, label: &str, note: &str) -> String {
        format!(
            "ds: {label} n={} plan_ms={:.3} expert_ms={:.3} attn_ms={:.3} \
             dense_ms={:.3} kv_ms={:.3} other_ms={:.3} total_ms={:.3} layers={} marks={} bad={} \
             ffn_ms={:.3} ep_ms={:.3} ltail_ms={:.3} other_rest_ms={:.3} seam_ms={:.3} \
             unrope_ms={:.3} prologue_final_ms={:.3} other_rest_rem_ms={:.3} kv_store_ms={:.3} \
             kv_mirror_ms={:.3} ring_push_ms={:.3} kv_rest_ms={:.3} pf_prologue_ms={:.3} \
             pf_setup_kv_ms={:.3} pf_final_ms={:.3} pf_rem_ms={:.3} pf_setup_w_ms={:.3} \
             pf_first_dense_ms={:.3} pfp_stage_ms={:.3} pfp_embed_ms={:.3} pfp_pgt_ms={:.3} \
             pfp_mask_ms={:.3} pfp_block_ms={:.3} pfp_rem_ms={:.3} ep_cycle_ms={:.3} \
             ep_disp_issue_ms={:.3} ep_disp_wait_ms={:.3} ep_comb_issue_ms={:.3} \
             ep_comb_wait_ms={:.3} ep_rem_ms={:.3} pgt_grow_ms={:.3} pgt_prep_ms={:.3} \
             pgt_sl_bt_ms={:.3} pgt_dense_bt_ms={:.3} pgt_rem_ms={:.3} ffn_hc_ms={:.3} \
             ffn_norm_ms={:.3} ffn_router_ms={:.3} ffn_route_ms={:.3} ffn_shexp_ms={:.3} \
             ffn_rem_ms={:.3} ({note})",
            self.n_seq,
            Self::ms(self.stage_ns[0]),
            Self::ms(self.stage_ns[1]),
            Self::ms(self.stage_ns[2]),
            Self::ms(self.stage_ns[3]),
            Self::ms(self.stage_ns[4]),
            Self::ms(self.other_ns),
            Self::ms(self.total_ns),
            self.layers,
            self.marks,
            self.bad,
            Self::ms(self.parts_ns[0]),
            Self::ms(self.parts_ns[1]),
            Self::ms(self.parts_ns[2]),
            Self::ms(self.other_rest_ns()),
            Self::ms(self.rest_parts_ns[0]),
            Self::ms(self.rest_parts_ns[1]),
            Self::ms(self.rest_parts_ns[2]),
            Self::ms(self.other_rest_rem_ns()),
            Self::ms(self.kv_parts_ns[0]),
            Self::ms(self.kv_parts_ns[1]),
            Self::ms(self.kv_parts_ns[2]),
            Self::ms(self.kv_rest_ns()),
            Self::ms(self.pf_parts_ns[PF_PROLOGUE]),
            Self::ms(self.pf_parts_ns[PF_SETUP_KV]),
            Self::ms(self.pf_parts_ns[PF_FINAL]),
            Self::ms(self.pf_rem_ns()),
            Self::ms(self.sl_ns[SL_SETUP_W]),
            Self::ms(self.sl_ns[SL_FIRST_DENSE]),
            Self::ms(self.pfp_parts_ns[PFP_STAGE]),
            Self::ms(self.pfp_parts_ns[PFP_EMBED]),
            Self::ms(self.pfp_parts_ns[PFP_PGT]),
            Self::ms(self.pfp_parts_ns[PFP_MASK]),
            Self::ms(self.pfp_parts_ns[PFP_BLOCK]),
            Self::ms(self.pfp_rem_ns()),
            Self::ms(self.ep_cycle_ns()),
            Self::ms(self.ep_parts_ns[EP_DISP_ISSUE]),
            Self::ms(self.ep_parts_ns[EP_DISP_WAIT]),
            Self::ms(self.ep_parts_ns[EP_COMB_ISSUE]),
            Self::ms(self.ep_parts_ns[EP_COMB_WAIT]),
            Self::ms(self.ep_rem_ns()),
            Self::ms(self.pgt_parts_ns[PGT_GROW]),
            Self::ms(self.pgt_parts_ns[PGT_PREP]),
            Self::ms(self.pgt_parts_ns[PGT_SL_BT]),
            Self::ms(self.pgt_parts_ns[PGT_DENSE_BT]),
            Self::ms(self.pgt_rem_ns()),
            Self::ms(self.ffn_parts_ns[FFN_HC]),
            Self::ms(self.ffn_parts_ns[FFN_NORM]),
            Self::ms(self.ffn_parts_ns[FFN_ROUTER]),
            Self::ms(self.ffn_parts_ns[FFN_ROUTE]),
            Self::ms(self.ffn_parts_ns[FFN_SHEXP]),
            Self::ms(self.ffn_rem_ns()),
        )
    }
}

/// Run-level accumulator (pure host; the values are already-taken step sums).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillStageAcc {
    pub forwards: u64,
    pub stage_ns: [u64; N_NAMED],
    pub other_ns: u64,
    /// The three other-split parts, summed over the section's forwards (nested
    /// inside `other_ns`, exactly like the step's own `parts_ns`).
    pub parts_ns: [u64; N_PARTS],
    /// The three other-rest-split parts, summed over the section's forwards
    /// (nested inside `other_rest_ns`).
    pub rest_parts_ns: [u64; N_REST_PARTS],
    /// The three kv-split parts, summed over the section's forwards (nested
    /// inside kv).
    pub kv_parts_ns: [u64; N_KV_PARTS],
    /// The three prologue_final-split parts, summed over the section's forwards
    /// (nested inside `prologue_final`).
    pub pf_parts_ns: [u64; N_PF_PARTS],
    /// The two companion slices, summed over the section's forwards (each keeps
    /// its primary tag, so they are read against the window they slice).
    pub sl_ns: [u64; N_SL],
    /// The five pf_prologue-split parts, summed over the section's forwards
    /// (nested inside `pf_prologue`).
    pub pfp_parts_ns: [u64; N_PFP_PARTS],
    /// The four ep-split parts, summed over the section's forwards (nested
    /// inside `ep`).
    pub ep_parts_ns: [u64; N_EP_PARTS],
    /// The four pgt-split parts, summed over the section's forwards (nested
    /// inside `pfp_pgt`).
    pub pgt_parts_ns: [u64; N_PGT_PARTS],
    /// The five ffn-split parts, summed over the section's forwards (nested
    /// inside `ffn`).
    pub ffn_parts_ns: [u64; N_FFN_PARTS],
    pub total_ns: u64,
    pub layers: u64,
    pub marks: u64,
    pub bad: u64,
    pub n_min: u32,
    pub n_max: u32,
}

impl PrefillStageAcc {
    /// Fold one forward in.
    pub fn add(&mut self, step: &PrefillStageStep) {
        if self.forwards == 0 {
            self.n_min = step.n_seq;
            self.n_max = step.n_seq;
        }
        self.n_min = self.n_min.min(step.n_seq);
        self.n_max = self.n_max.max(step.n_seq);
        self.forwards += 1;
        for (dst, v) in self.stage_ns.iter_mut().zip(step.stage_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        self.other_ns = self.other_ns.saturating_add(step.other_ns);
        for (dst, v) in self.parts_ns.iter_mut().zip(step.parts_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        for (dst, v) in self.rest_parts_ns.iter_mut().zip(step.rest_parts_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        for (dst, v) in self.kv_parts_ns.iter_mut().zip(step.kv_parts_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        for (dst, v) in self.pf_parts_ns.iter_mut().zip(step.pf_parts_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        for (dst, v) in self.sl_ns.iter_mut().zip(step.sl_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        for (dst, v) in self.pfp_parts_ns.iter_mut().zip(step.pfp_parts_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        for (dst, v) in self.ep_parts_ns.iter_mut().zip(step.ep_parts_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        for (dst, v) in self.pgt_parts_ns.iter_mut().zip(step.pgt_parts_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        for (dst, v) in self.ffn_parts_ns.iter_mut().zip(step.ffn_parts_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        self.total_ns = self.total_ns.saturating_add(step.total_ns);
        self.layers = self.layers.saturating_add(step.layers as u64);
        self.marks = self.marks.saturating_add(step.marks as u64);
        self.bad = self.bad.saturating_add(step.bad as u64);
    }

    /// Mean per forward, in milliseconds, in line order (plan..kv, other,
    /// total).
    pub fn mean_ms(&self) -> [f64; N_NAMED + 2] {
        let d = self.forwards.max(1) as f64;
        let mut out = [0.0f64; N_NAMED + 2];
        for (o, v) in out.iter_mut().zip(self.stage_ns.iter()) {
            *o = *v as f64 / 1e6 / d;
        }
        out[N_NAMED] = self.other_ns as f64 / 1e6 / d;
        out[N_NAMED + 1] = self.total_ns as f64 / 1e6 / d;
        out
    }

    /// Mean per forward of the three other-split parts, in [`PART_NAMES`] order,
    /// plus the computed residual (ffn, ep, ltail, other_rest).
    pub fn parts_mean_ms(&self) -> [f64; N_PARTS + 1] {
        let d = self.forwards.max(1) as f64;
        let mut out = [0.0f64; N_PARTS + 1];
        for (o, v) in out.iter_mut().zip(self.parts_ns.iter()) {
            *o = *v as f64 / 1e6 / d;
        }
        let rest = self
            .other_ns
            .saturating_sub(self.parts_ns.iter().fold(0u64, |a, v| a.saturating_add(*v)));
        out[N_PARTS] = rest as f64 / 1e6 / d;
        out
    }

    /// Mean per forward of the three other-rest-split parts, in
    /// [`REST_PART_NAMES`] order, plus the computed residual (seam, unrope,
    /// prologue_final, other_rest_rem).
    pub fn rest_parts_mean_ms(&self) -> [f64; N_REST_PARTS + 1] {
        let d = self.forwards.max(1) as f64;
        let mut out = [0.0f64; N_REST_PARTS + 1];
        for (o, v) in out.iter_mut().zip(self.rest_parts_ns.iter()) {
            *o = *v as f64 / 1e6 / d;
        }
        let rest = self
            .other_ns
            .saturating_sub(self.parts_ns.iter().fold(0u64, |a, v| a.saturating_add(*v)));
        let rem = rest.saturating_sub(
            self.rest_parts_ns
                .iter()
                .fold(0u64, |a, v| a.saturating_add(*v)),
        );
        out[N_REST_PARTS] = rem as f64 / 1e6 / d;
        out
    }

    /// Mean per forward of the three kv-split parts, in [`KV_PART_NAMES`]
    /// order, plus the computed residual (store, mirror, ring_push, kv_rest).
    pub fn kv_parts_mean_ms(&self) -> [f64; N_KV_PARTS + 1] {
        let d = self.forwards.max(1) as f64;
        let mut out = [0.0f64; N_KV_PARTS + 1];
        for (o, v) in out.iter_mut().zip(self.kv_parts_ns.iter()) {
            *o = *v as f64 / 1e6 / d;
        }
        let rest = self.stage_ns[ST_KV].saturating_sub(
            self.kv_parts_ns
                .iter()
                .fold(0u64, |a, v| a.saturating_add(*v)),
        );
        out[N_KV_PARTS] = rest as f64 / 1e6 / d;
        out
    }

    /// Mean per forward of the three prologue_final-split slices, in
    /// [`PF_PART_NAMES`] order, plus the computed residual (prologue,
    /// setup_kv, final, pf_rem).
    pub fn pf_parts_mean_ms(&self) -> [f64; N_PF_PARTS + 1] {
        let d = self.forwards.max(1) as f64;
        let mut out = [0.0f64; N_PF_PARTS + 1];
        for (o, v) in out.iter_mut().zip(self.pf_parts_ns.iter()) {
            *o = *v as f64 / 1e6 / d;
        }
        let seg = self.rest_parts_ns[REST_PF];
        let rest = seg.saturating_sub(
            self.pf_parts_ns
                .iter()
                .fold(0u64, |a, v| a.saturating_add(*v)),
        );
        out[N_PF_PARTS] = rest as f64 / 1e6 / d;
        out
    }

    /// Mean per forward of the two companion slices, in [`SL_NAMES`] order.
    /// They are not parts of any family: no residual is appended.
    pub fn slices_mean_ms(&self) -> [f64; N_SL] {
        let d = self.forwards.max(1) as f64;
        let mut out = [0.0f64; N_SL];
        for (o, v) in out.iter_mut().zip(self.sl_ns.iter()) {
            *o = *v as f64 / 1e6 / d;
        }
        out
    }

    /// Mean per forward of the five pf_prologue-split parts, in
    /// [`PFP_PART_NAMES`] order, plus the computed residual (stage, embed, pgt,
    /// mask, block, pfp_rem).
    pub fn pfp_parts_mean_ms(&self) -> [f64; N_PFP_PARTS + 1] {
        let d = self.forwards.max(1) as f64;
        let mut out = [0.0f64; N_PFP_PARTS + 1];
        for (o, v) in out.iter_mut().zip(self.pfp_parts_ns.iter()) {
            *o = *v as f64 / 1e6 / d;
        }
        let seg = self.pf_parts_ns[PF_PROLOGUE];
        let rest = seg.saturating_sub(
            self.pfp_parts_ns
                .iter()
                .fold(0u64, |a, v| a.saturating_add(*v)),
        );
        out[N_PFP_PARTS] = rest as f64 / 1e6 / d;
        out
    }

    /// Mean per forward of the four ep-split parts, in [`EP_PART_NAMES`] order,
    /// plus the computed residual (disp_issue, disp_wait, comb_issue, comb_wait,
    /// ep_rem). The chain term of the same tiling is the mean of the two named
    /// stages, `plan_ms + expert_ms`.
    pub fn ep_parts_mean_ms(&self) -> [f64; N_EP_PARTS + 1] {
        let d = self.forwards.max(1) as f64;
        let mut out = [0.0f64; N_EP_PARTS + 1];
        for (o, v) in out.iter_mut().zip(self.ep_parts_ns.iter()) {
            *o = *v as f64 / 1e6 / d;
        }
        let ep = self.parts_ns[PART_EP];
        let rest = ep.saturating_sub(
            self.ep_parts_ns
                .iter()
                .fold(0u64, |a, v| a.saturating_add(*v)),
        );
        out[N_EP_PARTS] = rest as f64 / 1e6 / d;
        out
    }

    /// Mean per forward of the four pgt-split parts, in [`PGT_PART_NAMES`]
    /// order, plus the computed residual (grow, prep, sl_bt, dense_bt,
    /// pgt_rem). The residual is the mean of the `comp5b_ensure` remainder, so
    /// on a summary that averages N forwards it is `N` times smaller than the
    /// same one-time cost shown on a single-forward line -- read it with
    /// `forwards` beside it.
    pub fn pgt_parts_mean_ms(&self) -> [f64; N_PGT_PARTS + 1] {
        let d = self.forwards.max(1) as f64;
        let mut out = [0.0f64; N_PGT_PARTS + 1];
        for (o, v) in out.iter_mut().zip(self.pgt_parts_ns.iter()) {
            *o = *v as f64 / 1e6 / d;
        }
        let pgt = self.pfp_parts_ns[PFP_PGT];
        let rest = pgt.saturating_sub(
            self.pgt_parts_ns
                .iter()
                .fold(0u64, |a, v| a.saturating_add(*v)),
        );
        out[N_PGT_PARTS] = rest as f64 / 1e6 / d;
        out
    }

    /// Mean per forward of the five ffn-split parts, in [`FFN_PART_NAMES`]
    /// order, plus the computed remainder (hc, norm, router, route, shexp,
    /// ffn_rem).
    pub fn ffn_parts_mean_ms(&self) -> [f64; N_FFN_PARTS + 1] {
        let d = self.forwards.max(1) as f64;
        let mut out = [0.0f64; N_FFN_PARTS + 1];
        for (o, v) in out.iter_mut().zip(self.ffn_parts_ns.iter()) {
            *o = *v as f64 / 1e6 / d;
        }
        let ffn = self.parts_ns[PART_FFN];
        let rest = ffn.saturating_sub(
            self.ffn_parts_ns
                .iter()
                .fold(0u64, |a, v| a.saturating_add(*v)),
        );
        out[N_FFN_PARTS] = rest as f64 / 1e6 / d;
        out
    }

    /// Mean per forward of the ep CYCLE (`ep + plan + expert`): the printed
    /// parent of the ep-split block, computed from the three accumulators so it
    /// can never disagree with them.
    pub fn ep_cycle_mean_ms(&self) -> f64 {
        let d = self.forwards.max(1) as f64;
        self.parts_ns[PART_EP]
            .saturating_add(self.stage_ns[ST_PLAN])
            .saturating_add(self.stage_ns[ST_EXPERT]) as f64
            / 1e6
            / d
    }

    /// The run aggregate line (mean per prefill forward). The other split is
    /// appended AFTER `bad`, exactly like the per-forward line, so an existing
    /// parser keeps reading the same fields in the same order.
    pub fn summary_line(&self) -> String {
        let m = self.mean_ms();
        let p = self.parts_mean_ms();
        let r = self.rest_parts_mean_ms();
        let k = self.kv_parts_mean_ms();
        let f = self.pf_parts_mean_ms();
        let c = self.slices_mean_ms();
        let q = self.pfp_parts_mean_ms();
        let e = self.ep_parts_mean_ms();
        let g = self.pgt_parts_mean_ms();
        let h = self.ffn_parts_mean_ms();
        let ec = self.ep_cycle_mean_ms();
        let d = self.forwards.max(1) as f64;
        format!(
            "ds: {PREFILL_STAGE_SUMMARY_LINE} forwards={} n_min={} n_max={} plan_ms={:.3} \
             expert_ms={:.3} attn_ms={:.3} dense_ms={:.3} kv_ms={:.3} other_ms={:.3} \
             total_ms={:.3} layers_per_forward={:.2} marks_per_forward={:.1} bad={} ffn_ms={:.3} \
             ep_ms={:.3} ltail_ms={:.3} other_rest_ms={:.3} seam_ms={:.3} unrope_ms={:.3} \
             prologue_final_ms={:.3} other_rest_rem_ms={:.3} kv_store_ms={:.3} kv_mirror_ms={:.3} \
             ring_push_ms={:.3} kv_rest_ms={:.3} pf_prologue_ms={:.3} pf_setup_kv_ms={:.3} \
             pf_final_ms={:.3} pf_rem_ms={:.3} pf_setup_w_ms={:.3} pf_first_dense_ms={:.3} \
             pfp_stage_ms={:.3} pfp_embed_ms={:.3} pfp_pgt_ms={:.3} pfp_mask_ms={:.3} \
             pfp_block_ms={:.3} pfp_rem_ms={:.3} ep_cycle_ms={:.3} ep_disp_issue_ms={:.3} \
             ep_disp_wait_ms={:.3} ep_comb_issue_ms={:.3} ep_comb_wait_ms={:.3} ep_rem_ms={:.3} \
             pgt_grow_ms={:.3} pgt_prep_ms={:.3} pgt_sl_bt_ms={:.3} pgt_dense_bt_ms={:.3} \
             pgt_rem_ms={:.3} ffn_hc_ms={:.3} ffn_norm_ms={:.3} ffn_router_ms={:.3} \
             ffn_route_ms={:.3} ffn_shexp_ms={:.3} ffn_rem_ms={:.3} \
             (mean per prefill forward, printed when the prefill section ends; \
             {PREFILL_STAGE_NOTE})",
            self.forwards,
            self.n_min,
            self.n_max,
            m[0],
            m[1],
            m[2],
            m[3],
            m[4],
            m[N_NAMED],
            m[N_NAMED + 1],
            self.layers as f64 / d,
            self.marks as f64 / d,
            self.bad,
            p[0],
            p[1],
            p[2],
            p[3],
            r[0],
            r[1],
            r[2],
            r[3],
            k[0],
            k[1],
            k[2],
            k[3],
            f[0],
            f[1],
            f[2],
            f[3],
            c[0],
            c[1],
            q[0],
            q[1],
            q[2],
            q[3],
            q[4],
            q[5],
            ec,
            e[0],
            e[1],
            e[2],
            e[3],
            e[4],
            g[0],
            g[1],
            g[2],
            g[3],
            g[4],
            h[0],
            h[1],
            h[2],
            h[3],
            h[4],
            h[5],
        )
    }
}

/// Process-global run accumulator (one rank per process; the flush happens on
/// the host between forwards).
static RUN_ACC: Mutex<PrefillStageAcc> = Mutex::new(PrefillStageAcc {
    forwards: 0,
    stage_ns: [0; N_NAMED],
    other_ns: 0,
    parts_ns: [0; N_PARTS],
    rest_parts_ns: [0; N_REST_PARTS],
    kv_parts_ns: [0; N_KV_PARTS],
    pf_parts_ns: [0; N_PF_PARTS],
    sl_ns: [0; N_SL],
    pfp_parts_ns: [0; N_PFP_PARTS],
    ep_parts_ns: [0; N_EP_PARTS],
    pgt_parts_ns: [0; N_PGT_PARTS],
    ffn_parts_ns: [0; N_FFN_PARTS],
    total_ns: 0,
    layers: 0,
    marks: 0,
    bad: 0,
    n_min: 0,
    n_max: 0,
});

fn acc_add(step: &PrefillStageStep) {
    let mut g = RUN_ACC.lock().unwrap_or_else(|e| e.into_inner());
    g.add(step);
}

/// Print the run aggregate once (no-op when no prefill forward was measured)
/// and reset the accumulator. Called when the batch entry sees the prefill
/// section end; exposed so a driver with its own section-end hook can call it.
pub fn flush_summary() {
    let acc = {
        let mut g = RUN_ACC.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *g)
    };
    if acc.forwards == 0 {
        return;
    }
    eprintln!("{}", acc.summary_line());
}

/// Number of events actually recorded (test-visible; 0 while disarmed).
static RECORDED: AtomicU64 = AtomicU64::new(0);

/// Events recorded since process start. Only an armed forward moves this.
pub fn recorded_marks() -> u64 {
    RECORDED.load(Ordering::Relaxed)
}

/// Whether a recorder is currently installed on this thread (test-visible).
pub fn active() -> bool {
    REC.with(|c| c.borrow().is_some())
}

/// The armed forward's recorder: the event chain, the tag that opens each
/// window, and the host-side counters. Dropping it destroys every event.
struct Recorder {
    ev: Vec<ig_kernels::XTimeEvent>,
    tags: Vec<u8>,
    /// The slice tag of each mark, parallel to `tags` (one entry per event).
    /// `KV_NONE` / `PF_NONE` / `SL_NONE` (all `u8::MAX`) mean "the window this
    /// mark opens carries no slice". The slice tag is interpreted in the
    /// namespace of its primary tag -- kv slices under `ST_KV`, prologue_final
    /// slices under `ST_PF`, companion slices under any other tag (a hold mark
    /// repeats its enclosing window's tag) -- so it is a SECOND classification
    /// and never moves the primary sum.
    subs: Vec<u8>,
    /// The pf_prologue part tag of each mark, parallel to `tags` (one entry per
    /// event). `PFP_NONE` (== `SL_NONE` == `u8::MAX`) means "this window is part
    /// of the `pf_prologue` residual". It is a THIRD classification: a window
    /// carrying a part keeps `tags[i] == ST_PF` and `subs[i] == PF_PROLOGUE`, so
    /// neither `pf_prologue_ms` nor any stage moves when it is read.
    pfps: Vec<u8>,
    /// The pgt part tag of each mark, parallel to `tags` (one entry per event).
    /// `PGT_NONE` (== `PF_NONE` == `u8::MAX`) means "this window is part of the
    /// `pfp_pgt` remainder". It is a FOURTH classification: a window carrying a
    /// pgt part keeps `tags[i] == ST_PF`, `subs[i] == PF_PROLOGUE` and
    /// `pfps[i] == PFP_PGT`, so neither `pfp_pgt_ms` nor any field above it
    /// moves when it is read.
    pgts: Vec<u8>,
    /// The ffn part tag of each mark, parallel to `tags` (one entry per event).
    /// `FFN_NONE` (== `u8::MAX`) means "this window is part of the `ffn`
    /// remainder". It is a FIFTH classification: a window carrying an ffn part
    /// keeps `tags[i] == ST_FFN`, so neither `ffn_ms` nor any field above it
    /// moves when it is read.
    ffns: Vec<u8>,
    /// Whether the pf_prologue split may still record (the chain's opening
    /// window). Set at install and cleared by the first `ST_DENSE` mark, which
    /// is where the opening window ends: a forward whose rows need more than one
    /// block re-enters `block_prologue` after that mark, and those later blocks
    /// must not charge their prologue to the opening window (they would move
    /// time out of the stage that owns it). The recorder latches, not the call
    /// site.
    pfp_open: bool,
    /// Companion slices already measured in THIS forward. Each is measured once
    /// (the first weight resolution, the first dense window), so a multi-block
    /// or multi-group forward cannot count it twice: the recorder latches, not
    /// the call site.
    sl_seen: [bool; N_SL],
    /// The companion slice currently open (a `mark_slice` without its
    /// `mark_slice_end`), so an end without an open slice is a no-op.
    sl_open: Option<u8>,
    n_seq: u32,
    layers: u32,
    bad: u32,
    /// Host instant of the last mark of this forward (section group only; None
    /// while no section is open, so an armed run without a section pays
    /// nothing per mark).
    last_mark_host: Option<std::time::Instant>,
    /// Whether the section group wants the post-mark tail of this forward.
    track_tail: bool,
    /// The ep split's four host-wall parts of THIS forward, in
    /// [`EP_PART_NAMES`] order. Host instants only: no event, no device call, and
    /// no clock read while disarmed (the brackets ask `ep_stamp` first).
    ep_ns: [u64; N_EP_PARTS],
    /// The ep-RESIDUAL split's marks of THIS forward: `(event index, window)`,
    /// appended in mark order, so a cursor over the list in `finish_inner`
    /// attributes each delta to the window its opening mark named. Sparse on
    /// purpose: a window whose mark never ran (a hook branch this lane does not
    /// take) simply has no entry and shows up in `rem`/`refused`, instead of a
    /// parallel vector that could silently desynchronise from `tags`.
    ep_marks: Vec<(u32, u8)>,
    /// Marks the ep-residual split refused because the window it landed in was
    /// not an `ST_EP` window (the structural hold rule). Counted, never hidden:
    /// a non-zero value means "the marks did not tile the ep windows here".
    ep_refused: u32,
    /// The kv_rest split's marks of THIS forward: `(event index, window,
    /// launched)`, appended in mark order, so a cursor over the list in
    /// `finish_inner` attributes each delta to the window its opening mark
    /// named. Sparse on purpose (the same reason as `ep_marks`): a window whose
    /// mark never ran simply has no entry and shows up in `rem`/`refused`.
    /// `launched` is the host-side label of the indexer window: it says whether
    /// the bracket it opens contains the one `dsv4_comp_step_run` launch, so
    /// P3's device/host label is checkable per window WITHOUT a third event.
    kvw_marks: Vec<(u32, u8, bool)>,
    /// Rig v2: how many recursion LAUNCHES the indexer windows of this forward
    /// contained, counted at the call site (`note_kvw_launch` once per launch:
    /// the per-run loop's N launches, or the per-layer descriptor launch's
    /// one). This is the `idx_launch_n` field; it is NOT the window count, and
    /// with the per-layer bracket the two differ by construction (43 windows,
    /// 168 launches on the unarmed arm, 21 on the armed one).
    kvw_launch_cnt: u32,
    /// Rig v2: how many emits the indexer recursion produced this forward,
    /// accumulated from the engine's own `emit_run(r, pos0)` schedule (no new
    /// device call). Both arms must read the same value: the descriptor launch
    /// changes the grid, never the work.
    kvw_emit_n: u64,
    /// The kv_rest split's three host brackets of THIS forward, in
    /// [`KV_WINDOW_NAMES`] order. Host instants only: no event, no device call,
    /// and no clock read while disarmed (the brackets ask `kv_stamp` first).
    kvw_host_ns: [u64; N_KV_WINDOWS],
    /// Marks the kv_rest split refused because the window they landed in was not
    /// an `ST_KV` window (the structural hold rule). Counted, never hidden: a
    /// non-zero value means "the marks did not tile the kv residual windows
    /// here" and `rem_ms`/the window counts say how far off.
    kvw_refused: u32,
    /// The attn split's two host brackets of THIS forward (the compressor and the
    /// attention call), in [`ATTN_WINDOW_NAMES`] order. Host instants only: no
    /// event, no device call, and no clock read below L1 (the brackets ask
    /// [`attn_stamp`] first).
    attn_host_ns: [u64; N_ATTN_WINDOWS],
    /// The two HOST-ONLY halves of the `call` bracket of THIS forward, in
    /// [`ATTN_HOST_SPLIT_NAMES`] order. They tile `attn_host_ns[ATTN_CALL]`:
    /// head starts at the call's opening stamp and tail ends at its closing
    /// stamp, and no second closing clock is read. Zeros on the per-token
    /// branch, where no head boundary is recorded.
    attn_call_split_ns: [u64; N_ATTN_HOST_SPLIT],
    /// The opening stamp of the `call` bracket currently open on this thread
    /// (`None` outside one). Set by [`attn_call_open`] and consumed by the
    /// head boundary, so the callee that owns the page-row build does not need
    /// the caller's local stamp passed through its signature.
    attn_call_open: Option<std::time::Instant>,
    /// The stamp of the `call` bracket's head/tail boundary, or `None` until
    /// the page-row builder records it.
    attn_call_head_end: Option<std::time::Instant>,
    /// How many `call` brackets recorded the head boundary (the line's
    /// `host_split_n`). Equals `call_n` on the batched branch and 0 on the
    /// per-token branch, so a silent branch change is visible.
    attn_call_split_n: u32,
    /// Marks the attn split refused because the window they landed in was not an
    /// `attn` window (the structural hold rule). Counted, never hidden: a
    /// non-zero value means the added L1 marks did not land where the brackets
    /// say, and P0 rejects the rep.
    attn_refused: u32,
    /// Measurement hygiene (`IG_PREFILL_HYGIENE`): this forward is the process's
    /// WARM forward. Its line prints under [`PREFILL_WARM_LINE`] and it is never
    /// folded into the run accumulator, so the summary keeps describing the
    /// measured forward only.
    warm: bool,
}

impl Recorder {
    fn new(n_seq: usize, warm: bool) -> Self {
        Self {
            ev: Vec::new(),
            tags: Vec::new(),
            subs: Vec::new(),
            pfps: Vec::new(),
            pgts: Vec::new(),
            ffns: Vec::new(),
            pfp_open: true,
            sl_seen: [false; N_SL],
            sl_open: None,
            n_seq: n_seq as u32,
            layers: 0,
            bad: 0,
            last_mark_host: None,
            track_tail: section_active(),
            ep_ns: [0; N_EP_PARTS],
            ep_marks: Vec::new(),
            ep_refused: 0,
            kvw_marks: Vec::new(),
            kvw_launch_cnt: 0,
            kvw_emit_n: 0,
            kvw_host_ns: [0; N_KV_WINDOWS],
            kvw_refused: 0,
            attn_host_ns: [0; N_ATTN_WINDOWS],
            attn_call_split_ns: [0; N_ATTN_HOST_SPLIT],
            attn_call_open: None,
            attn_call_head_end: None,
            attn_call_split_n: 0,
            attn_refused: 0,
            warm,
        }
    }
}

/// Measurement hygiene (`IG_PREFILL_HYGIENE`): the NEXT prefill forward of this
/// process is the WARM one. It is consumed by `begin_batch` on EVERY shape, so a
/// role that does not meet a prefill forward is dropped (and named) instead of
/// moving to a later forward -- that would silently exclude a measured forward
/// from the summary.
static WARM_PENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Arm the next prefill forward as the warm forward. Returns whether the role
/// can be recorded (the stage switch is armed); a warm forward on a lane without
/// the instrument still pays the mounts, it just prints no line.
pub fn warm_arm() -> bool {
    let armed = matches!(on(), Ok(true));
    if armed {
        WARM_PENDING.store(true, Ordering::SeqCst);
    }
    armed
}

/// Drop a pending warm role (idempotent). The driver calls it after its warm
/// pass, so an error return can never leave the role armed.
pub fn warm_disarm() {
    WARM_PENDING.store(false, Ordering::SeqCst);
}

/// Consume a pending warm role (a swap, so exactly one forward can see it).
fn take_warm_role() -> bool {
    WARM_PENDING.swap(false, Ordering::SeqCst)
}

thread_local! {
    static REC: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

fn take_recorder() -> Option<Recorder> {
    REC.with(|c| c.borrow_mut().take())
}

fn armed_line_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "ds: {PREFILL_STAGE_ARMED_LINE} switch={PREFILL_STAGE_SWITCH}=1 stages={} \
             kv_parts={} pf_parts={} pfp_parts={} ep_parts={} pgt_parts={} ffn_parts={} slices={} event_based=1 (one {PREFILL_STAGE_LINE} line per \
             batch prefill forward and one {PREFILL_STAGE_SUMMARY_LINE} when the prefill section \
             ends; the kv parts and the pf_parts are a second classification of windows that stay \
             charged to kv and to prologue_final, so they never move either field, and the slices \
             are companion windows that keep their own primary tag; the ep parts are HOST-WALL \
             brackets inside the ep window (no CUDA event, no device call) taken in the DeepEP \
             device hook, so they never move ep_ms and the chain term is plan_ms + expert_ms; \
             the pgt parts are a FOURTH classification inside pfp_pgt (one event window per part, \
             same event chain), so they never move pfp_pgt and their remainder is the comp5b \
             ensure; the ffn parts are a FIFTH classification inside the ffn part of other (one event \
             window per part, same event chain), so they never move ffn_ms; default off: unset/0 \
             creates no event, records nothing and allocates nothing)",
            TAG_NAMES.join(","),
            KV_PART_NAMES.join(","),
            PF_PART_NAMES.join(","),
            PFP_PART_NAMES.join(","),
            EP_PART_NAMES.join(","),
            PGT_PART_NAMES.join(","),
            FFN_PART_NAMES.join(","),
            SL_NAMES.join(",")
        );
    });
}

/// Named skip reasons already printed by this group (module-level so the tests
/// can pin the refusal without a device).
static SKIP_SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// The refusals printed so far (test-visible; empty while disarmed).
#[cfg(test)]
fn skip_reasons() -> Vec<&'static str> {
    SKIP_SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

fn skip_once(reason: &'static str, detail: &str) {
    let first = {
        let mut g = SKIP_SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if g.contains(&reason) {
            false
        } else {
            g.push(reason);
            true
        }
    };
    if first {
        eprintln!(
            "ds: {PREFILL_STAGE_SKIP_LINE} reason={reason} {detail} (the stage windows are CUDA \
             event deltas; an unreadable or captured forward is skipped instead of being printed \
             with fabricated numbers)"
        );
    }
}

/// Create and record one event on the forward's stream. The Err is the device
/// refusal (the caller counts it in bad).
fn record_event() -> std::result::Result<ig_kernels::XTimeEvent, ()> {
    let e = ig_kernels::XTimeEvent::new().map_err(|_| ())?;
    e.record().map_err(|_| ())?;
    RECORDED.fetch_add(1, Ordering::Relaxed);
    Ok(e)
}

fn install(n_seq: usize, warm: bool) -> bool {
    let mut rec = Recorder::new(n_seq, warm);
    // The forward's opening stamp: the engine prologue (phase_prologue + the
    // first block_prologue, setup_kv included) through the first layer entry.
    // It was charged to other; the other-rest split names it prologue_final's
    // opening window, so `other` -- a residual -- keeps its reading. The
    // prologue_final split charges this window to the prologue slice, and the
    // setup_kv marks inside phase_prologue cut it into disjoint prologue /
    // setup_kv slices.
    match record_event() {
        Ok(e) => {
            rec.tags.push(ST_PF as u8);
            rec.subs.push(PF_PROLOGUE as u8);
            rec.pfps.push(PFP_NONE);
            rec.pgts.push(PGT_NONE);
            rec.ffns.push(FFN_NONE);
            rec.ev.push(e);
        }
        Err(()) => {
            skip_once("event_create", "where=start");
            return false;
        }
    }
    REC.with(|c| *c.borrow_mut() = Some(rec));
    true
}

fn cancel() {
    let _ = take_recorder();
}

/// Every family sum one prefill forward's event chain accumulates into: the tag
/// windows, the three kv parts, the three prologue_final parts, the five
/// pf_prologue parts, the four pgt parts, the five ffn parts, the SIX attn
/// windows and the two companion slices. Filled by [`charge_family`], one
/// recorded window at a time, from the SAME deltas `finish_inner` walks, so each
/// classification is a window of the family that owns it and can never move a
/// field. One struct instead of seven parallel arrays because the attn part
/// numbering has to be pinned by a test that runs the REAL ladder, and a test can
/// only run it if the ladder is a function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FamilyWins {
    /// The tag windows, in `TAG_NAMES` order.
    win: [u64; N_TAGS],
    /// The kv-split parts (nested inside `win[ST_KV]`).
    kv: [u64; N_KV_PARTS],
    /// The prologue_final-split parts (nested inside `win[ST_PF]`).
    pf: [u64; N_PF_PARTS],
    /// The pf_prologue-split parts (nested inside `pf[PF_PROLOGUE]`).
    pfp: [u64; N_PFP_PARTS],
    /// The pgt-split parts (nested inside `pfp[PFP_PGT]`).
    pgt: [u64; N_PGT_PARTS],
    /// The ffn-split parts (nested inside `win[ST_FFN]`).
    ffn: [u64; N_FFN_PARTS],
    /// The attn split's six windows, in [`ATTN_WINDOW_NAMES`] order. They TILE
    /// `win[ST_ATTN]` by construction: every `ST_ATTN` delta is charged to
    /// exactly one of them, or counted as unattributed.
    attn: [u64; N_ATTN_WINDOWS],
    /// Windows observed per attn window (the counts P0 checks against
    /// `layers`/`n_seq`).
    attn_n: [u32; N_ATTN_WINDOWS],
    /// `ST_ATTN` windows whose part byte names no attn window. Counted and
    /// printed, never charged to a slice: a non-zero value means the six windows
    /// did NOT tile attn, and `rem_ms` on the line says by how much.
    attn_unattributed: u32,
    /// The two companion slices (`setup_w`, `first_dense`), which keep their own
    /// primary tag and are not parts of any family.
    sl: [u64; N_SL],
}

impl FamilyWins {
    /// All zeros: the state of a forward that recorded nothing.
    fn zero() -> Self {
        Self {
            win: [0; N_TAGS],
            kv: [0; N_KV_PARTS],
            pf: [0; N_PF_PARTS],
            pfp: [0; N_PFP_PARTS],
            pgt: [0; N_PGT_PARTS],
            ffn: [0; N_FFN_PARTS],
            attn: [0; N_ATTN_WINDOWS],
            attn_n: [0; N_ATTN_WINDOWS],
            attn_unattributed: 0,
            sl: [0; N_SL],
        }
    }
}

/// Charge ONE recorded window's delta to the families of the accumulation ladder.
/// This is exactly the ladder `finish_inner` runs over the forward's event chain,
/// extracted so the attn part numbering and the companion-slice fallback are
/// pinned by a unit test that executes the real code path.
///
/// The order is the contract, and the attn branch is BEFORE the companion
/// fallback ON PURPOSE: `subs` is interpreted in the namespace of its primary tag,
/// and the last clause (`sub < N_SL`) means "this window is a companion slice".
/// An attn part byte that ever fell below `N_SL` would therefore charge the
/// 46 ms layer-front window to `pf_setup_w`/`pf_first_dense` -- and the
/// companion closure check cannot see it (46 < 176 and 46 < 90). With the tag
/// test first, such a byte is counted as UNATTRIBUTED and printed instead. The
/// part bytes are also all >= `N_SL` ([ATTN_SUB_BASE]), so the two defences are
/// independent.
fn charge_family(t: usize, sub: u8, pfp: u8, pgt: u8, ffn: u8, ns: u64, w: &mut FamilyWins) {
    if t >= N_TAGS {
        return;
    }
    w.win[t] = w.win[t].saturating_add(ns);
    if t == ST_KV {
        if (sub as usize) < N_KV_PARTS {
            w.kv[sub as usize] = w.kv[sub as usize].saturating_add(ns);
        }
        return;
    }
    if t == ST_PF {
        if (sub as usize) < N_PF_PARTS {
            w.pf[sub as usize] = w.pf[sub as usize].saturating_add(ns);
        }
        // The pf_prologue split: a THIRD classification of the SAME delta, read
        // under `ST_PF` only (not under the slice), so a part mark that landed on
        // a setup_kv or final window pushes the part sum above `pf_prologue` and
        // `pfp_closes()` reports it instead of hiding it.
        if (pfp as usize) < N_PFP_PARTS {
            w.pfp[pfp as usize] = w.pfp[pfp as usize].saturating_add(ns);
        }
        // The pgt split: a FOURTH classification, stamped only while the window
        // is inside the `PFP_PGT` part.
        if (pgt as usize) < N_PGT_PARTS {
            w.pgt[pgt as usize] = w.pgt[pgt as usize].saturating_add(ns);
        }
        return;
    }
    if t == ST_FFN {
        // The ffn split: a FIFTH classification, counted again under the part
        // that opened it.
        if (ffn as usize) < N_FFN_PARTS {
            w.ffn[ffn as usize] = w.ffn[ffn as usize].saturating_add(ns);
        }
        return;
    }
    if t == ST_ATTN {
        // The attn split: the tag test comes FIRST, so no attn part byte can ever
        // reach the companion fallback below (see the doc comment).
        match attn_win_index(sub) {
            Some(k) => {
                w.attn[k] = w.attn[k].saturating_add(ns);
                w.attn_n[k] = w.attn_n[k].saturating_add(1);
            }
            None => {
                w.attn_unattributed = w.attn_unattributed.saturating_add(1);
            }
        }
        return;
    }
    // The companion slices: the same delta counted a second time under the slice
    // that opened it, in the namespace of its primary tag (a hold mark repeats
    // its enclosing window's tag, so that window stays charged to the stage that
    // already owned it).
    let sub = sub as usize;
    if sub < N_SL {
        w.sl[sub] = w.sl[sub].saturating_add(ns);
    }
}

fn finish_inner() -> Option<PrefillStageStep> {
    let rec = take_recorder()?;
    if rec.ev.len() < 2 {
        return None;
    }
    // One drain: the merged prefill's output head already reads logits back
    // (which syncs), but a prefill forward without a head read is legal and
    // elapsed() must never read a pending event. Outside any capture by
    // construction (mark() refuses there). Inside an open section this wait is
    // a member of drain_ms, so the epilogue can separate "waiting here" from
    // the head and the tail; with no section open the stamp is None and costs
    // one cached bool test (no clock read).
    let drain_t0 = section_stamp();
    let _ = ig_kernels::sync();
    section_lap_aux(AUX_DRAIN, drain_t0);
    // Every family sum of this forward, filled by `charge_family` one
    // recorded window at a time (see its doc comment for the ladder order and
    // for why the attn branch precedes the companion slices).
    let mut fw = FamilyWins::zero();
    // The ep-residual split: one device window per ep mark, accumulated from the
    // SAME deltas the stage windows come from, so the split is a second
    // classification of the ep window and can never move it. The mark list is
    // sparse and in mark order, so a cursor is enough.
    let mut ep_win = [0u64; N_EP_WINDOWS];
    let mut ep_cursor = 0usize;
    // The kv_rest split: the same deltas, attributed to the window its opening
    // mark named, with the indexer window counted a second time under its
    // launch / no-launch sub-population (the recorder's host-side flag). It adds
    // no event of its own beyond the two marks.
    let mut kvw_win = [0u64; N_KV_WINDOWS];
    let mut kvw_n = [0u32; N_KV_WINDOWS];
    let mut kvw_launch = [0u64; N_KV_WINDOWS];
    let mut kvw_launch_n = [0u32; N_KV_WINDOWS];
    let mut kvw_cursor = 0usize;
    let mut bad = rec.bad;
    for i in 0..rec.ev.len() - 1 {
        match rec.ev[i + 1].elapsed(&rec.ev[i]) {
            Ok(us) => {
                let ns = us_to_ns(us);
                let t = rec.tags[i] as usize;
                // The family ladder (tag windows, kv/pf/pfp/pgt/ffn parts, the
                // attn split, the companion slices), one function so a test can
                // run the REAL ladder instead of a copy of it.
                charge_family(
                    t,
                    rec.subs[i],
                    rec.pfps[i],
                    rec.pgts[i],
                    rec.ffns[i],
                    ns,
                    &mut fw,
                );
                // The ep-residual window this delta belongs to, if any.
                if ep_cursor < rec.ep_marks.len() && rec.ep_marks[ep_cursor].0 as usize == i {
                    let w = rec.ep_marks[ep_cursor].1 as usize;
                    if w < N_EP_WINDOWS {
                        ep_win[w] = ep_win[w].saturating_add(ns);
                    }
                    ep_cursor += 1;
                }
                // The kv_rest window this delta belongs to, if any.
                if kvw_cursor < rec.kvw_marks.len() && rec.kvw_marks[kvw_cursor].0 as usize == i {
                    let (_, w, launched) = rec.kvw_marks[kvw_cursor];
                    let w = w as usize;
                    if w < N_KV_WINDOWS {
                        kvw_win[w] = kvw_win[w].saturating_add(ns);
                        kvw_n[w] = kvw_n[w].saturating_add(1);
                        if launched {
                            kvw_launch[w] = kvw_launch[w].saturating_add(ns);
                            kvw_launch_n[w] = kvw_launch_n[w].saturating_add(1);
                        }
                    }
                    kvw_cursor += 1;
                }
            }
            Err(_) => bad += 1,
        }
    }
    let last = rec.ev.len() - 1;
    let total = match rec.ev[last].elapsed(&rec.ev[0]) {
        Ok(us) => us_to_ns(us),
        Err(_) => fw.win.iter().sum(),
    };
    let named = [
        fw.win[ST_PLAN],
        fw.win[ST_EXPERT],
        fw.win[ST_ATTN],
        fw.win[ST_DENSE],
        fw.win[ST_KV],
    ];
    // The other split: the same window sums the named stages come from, so the
    // three parts are slices of this forward's one event chain and other_ns
    // (total minus the five named) keeps its pre-split reading.
    let parts = [fw.win[ST_FFN], fw.win[ST_EP], fw.win[ST_LTAIL]];
    // The other-rest split: the three windows the run loop and the layer body
    // already open, re-tagged from other, plus the chain's opening window. The
    // named stages are untouched, so other (a residual) keeps its reading.
    let rest_parts = [fw.win[ST_SEAM], fw.win[ST_UNROPE], fw.win[ST_PF]];
    let step = PrefillStageStep::account(
        rec.n_seq,
        named,
        total,
        rec.layers,
        rec.ev.len() as u32,
        bad,
    )
    .with_parts(parts)
    .with_rest_parts(rest_parts)
    .with_kv_parts(fw.kv)
    .with_pf_parts(fw.pf)
    .with_slices(fw.sl)
    .with_pfp_parts(fw.pfp)
    .with_ep_parts(rec.ep_ns)
    .with_pgt_parts(fw.pgt)
    .with_ffn_parts(fw.ffn);
    // Section group (armed only): this forward's six-mark total is what the
    // section's forwards_ms sums, and the host span after the last mark is its
    // post-mark tail (the output head, the logits readback sync, the phase
    // epilogue). Both are folded in before the line prints, so a print failure
    // could never drop them; with no section open this is a thread-local None
    // test.
    if rec.track_tail && !rec.warm {
        let done = std::time::Instant::now();
        let tail_ns = rec
            .last_mark_host
            .map(|t| dur_ns(done.saturating_duration_since(t)))
            .unwrap_or(0);
        section_note_forward(&step, tail_ns, done);
    }
    if bad > 0 {
        skip_once(
            "event_read",
            &format!(
                "windows={} bad={bad} total_ms={:.3}",
                rec.ev.len().saturating_sub(1),
                PrefillStageStep::ms(step.total_ns)
            ),
        );
    }
    // The ep-residual split's per-forward line (its own sub-switch only, so an
    // unarmed run prints nothing here and the shipped output is unchanged).
    if !rec.ep_marks.is_empty() || rec.ep_refused > 0 {
        eprintln!(
            "{}",
            ep_window_text(
                &ep_win,
                &rec.ep_ns,
                step.ep_ns(),
                step.ep_rem_ns(),
                rec.ep_marks.len() as u32,
                rec.ep_refused,
                rec.layers,
                rec.warm,
            )
        );
    }
    // The kv_rest split's per-forward line (its own sub-switch only, so an
    // unarmed run prints nothing here and the shipped output is unchanged).
    if !rec.kvw_marks.is_empty() || rec.kvw_refused > 0 {
        eprintln!(
            "{}",
            kv_window_text(
                &kvw_win,
                &kvw_n,
                &kvw_launch,
                &kvw_launch_n,
                rec.kvw_launch_cnt,
                rec.kvw_emit_n,
                &rec.kvw_host_ns,
                step.kv_rest_ns(),
                rec.kvw_marks.len() as u32,
                rec.kvw_refused,
                rec.layers,
                rec.warm,
            )
        );
    }
    // The attn split's per-forward line (its own sub-switch only, so an unarmed
    // run prints nothing here and the shipped output is unchanged). One line per
    // forward at either rung; `rung=` names which one, and `l1_marks=` is the
    // measured number of the three added marks (129 at L1, 0 at L0a), so the two
    // rungs are distinguishable from the line alone.
    if attn_windows_on()
        && (fw.attn_n.iter().any(|n| *n > 0) || fw.attn_unattributed > 0 || rec.attn_refused > 0)
    {
        eprintln!(
            "{}",
            attn_window_text(
                &fw.attn,
                &fw.attn_n,
                &rec.attn_host_ns,
                fw.win[ST_ATTN],
                rec.ev.len() as u32,
                rec.attn_refused,
                fw.attn_unattributed,
                rec.layers,
                rec.n_seq,
                attn_l1(),
                rec.warm,
                &rec.attn_call_split_ns,
                rec.attn_call_split_n,
            )
        );
    }
    // Round five (IG_PREFILL_PAGEROW_DEV, batch lane): the structured census of
    // the device page-row writer, one line per forward, printed only while the
    // switch is armed so an unarmed run's output is byte for byte unchanged.
    // It is a COUNT, not a grep: dev_n is the number of covered calls, dev_rows
    // the page-table rows the device wrote, host_rows the rows a covered call
    // site still built on the host (the contract is zero), and tab_uploads the
    // refreshes of the device-resident block table. A run whose dev_rows does
    // not equal the lane's census rows did not fire the lane it claims.
    if crate::pagerow_dev::on() {
        let (dev_n, dev_rows, launches, host_rows, tab_up, tab_rows, cmp) =
            crate::pagerow_dev::stats();
        eprintln!(
            "ds: {} forwards=1 warm={} pagerow_dev_n={} pagerow_dev_rows={} pagerow_dev_launch_n={} pagerow_host_rows={} pagerow_tab_uploads={} pagerow_tab_rows={} pagerow_selftest_cmp={}",
            crate::pagerow_dev::PAGEROW_DEV_STATS_LINE,
            u8::from(rec.warm),
            dev_n,
            dev_rows,
            launches,
            host_rows,
            tab_up,
            tab_rows,
            cmp
        );
    }
    // Measurement hygiene: the warm forward prints under its own tag and is NOT
    // folded into the run accumulator, so PREFLOW_STAGE_SUMMARY still reads
    // forwards=1 and describes the measured forward only.
    if rec.warm {
        eprintln!("{}", step.warm_line());
        return Some(step);
    }
    eprintln!("{}", step.line());
    acc_add(&step);
    // The recorder (and with it every event it owns) is dropped here.
    Some(step)
}

/// RAII handle of one measured forward: finish() prints the line, dropping
/// without it discards the recorder (an early return or an error path).
pub struct StageScope {
    done: bool,
}

impl StageScope {
    /// Record the closing stamp, read the windows, print the line and fold the
    /// forward into the run accumulator.
    pub fn finish(mut self) {
        self.done = true;
        let _ = finish_inner();
    }
}

impl Drop for StageScope {
    fn drop(&mut self) {
        if !self.done {
            cancel();
        }
    }
}

/// Open one measured forward when the switch is armed and this is a prefill
/// shape. Also performs the section-end flush for an empty/decode forward, so
/// a driver that enters the eager batch body directly gets the same per-run
/// aggregate without a second hook.
pub fn begin_batch<I: Iterator<Item = usize>>(lens: I) -> Res<Option<StageScope>> {
    if !on()? {
        return Ok(None);
    }
    begin_batch_body(lens)
}

/// The armed body of [`Self::begin_batch`], also reachable from the tests (the
/// switch cannot be armed inside the test process, so the capture refusal has to
/// be pinned without it).
fn begin_batch_body<I: Iterator<Item = usize>>(lens: I) -> Res<Option<StageScope>> {
    // A pending warm role is consumed HERE, on every shape: a role that does not
    // meet a prefill forward is dropped by name instead of moving to the next
    // forward (that would exclude a measured forward from the summary).
    let warm = take_warm_role();
    let (shape, n) = classify(lens);
    match shape {
        Shape::Prefill => {}
        Shape::Mixed => {
            if warm {
                skip_once("warm_not_prefill", "where=begin shape=mixed");
            }
            return Ok(None);
        }
        Shape::Empty | Shape::Decode => {
            if warm {
                skip_once("warm_not_prefill", "where=begin shape=decode");
            }
            flush_summary();
            return Ok(None);
        }
    }
    if ig_kernels::ep_capture_guard::armed() {
        skip_once("inside_capture", "where=begin");
        return Ok(None);
    }
    armed_line_once();
    // The ep-residual split's own arming witness (one line per process, and only
    // while its sub-switch is armed): the switch name and the window names, so a
    // lease can prove the instrument was on instead of inferring it from a field.
    ep_window_armed_line_once();
    // The kv_rest split's own arming witness (same discipline, its own switch).
    kv_window_armed_line_once();
    // The attn split's arming witness: ONE line per process, carrying the rung
    // the switch selected (L0a = no new event, L1 = three marks per layer), so a
    // lease can prove which instrument it ran instead of inferring it.
    attn_window_armed_line_once();
    // A stale recorder from a previous forward (an error path that dropped its
    // guard without finishing) is discarded here before the new chain starts.
    cancel();
    if !install(n, warm) {
        return Ok(None);
    }
    Ok(Some(StageScope { done: false }))
}

/// Section-end hook for a batch entry that may not reach begin_batch (the
/// whole-step decode graph lane). A prefill or mixed shape is not a boundary.
pub fn note_batch_forward<I: Iterator<Item = usize>>(lens: I) -> Res<()> {
    if !on()? {
        return Ok(());
    }
    let (shape, _n) = classify(lens);
    if matches!(shape, Shape::Empty | Shape::Decode) {
        flush_summary();
    }
    Ok(())
}

/// Record one mark of the current forward. No-op unless the switch is armed
/// and a recorder is installed; a capture is refused with the named skip line.
#[inline]
pub fn mark(tag: usize) {
    if !fast_on() || tag >= N_TAGS {
        return;
    }
    mark_body(tag);
}

/// The cached latch of the ep-residual split's own sub-switch
/// (`IG_PREFILL_EP_WINDOWS`). Off unless the value is exactly `1` or `true`;
/// a typo therefore reads as off and is visible in the one arming witness line
/// (`PREFLOW_EP_WINDOW_ARMED`), never as a silently unarmed measurement.
#[inline]
fn ep_windows_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var(PREFILL_EP_WINDOW_SWITCH).ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// The once-per-process arming witness: the switch NAME and the value it was
/// read as. Printed only while the stage profile is armed, so a lane without the
/// instrument pays nothing.
fn ep_window_armed_line_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !ep_windows_on() {
            return;
        }
        eprintln!(
            "ds: {PREFILL_EP_WINDOW_ARMED_LINE} switch={PREFILL_EP_WINDOW_SWITCH}=1 \
             windows={} (device windows on the forward's own stream, no new stream, no \
             synchronisation, no D2H; w1 is the known-zero negative control and the four \
             bracket-aligned windows are disp_issue/disp_wait/comb_issue/comb_wait)",
            EP_WINDOW_NAMES.join(",")
        );
    });
}

/// Record one mark that OPENS an ep-residual window: the primary tag stays
/// `ST_EP` (so `ep_ms`, `ep_rem_ms` and every stage keep their readings and
/// their window set) and `part` names the window in [`EP_WINDOW_NAMES`] order
/// (`w0_ms` .. `w8_ms` on the `PREFLOW_EP_WINDOW` line). Exactly the same event
/// count as [`mark`]: one event, one byte in the sparse mark list.
///
/// The hold rule is STRUCTURAL: a mark records only while the stage chain has
/// already opened an `ST_EP` window (the phase_a-end mark and the chain-exit
/// mark are the only two openers), so a stray call site can neither invent a
/// window nor steal time from a stage this split does not classify. A mark that
/// arrives anywhere else is counted in `refused` and shows up in `rem`.
///
/// Disarmed (the default, or any lane without `IG_PREFILL_STAGE_PROFILE`):
/// one cached bool test and a return -- no event, no clock read, no allocation.
#[inline]
pub fn mark_ep_window(part: usize) {
    if !fast_on() || part >= N_EP_WINDOWS || !ep_windows_on() {
        return;
    }
    mark_body_ep(part as u8);
}

/// The phase_a-end and chain-exit `ST_EP` marks. With the ep-residual split
/// armed they open `a_entry` / `b_lead`; with it unset they record the plain
/// `ST_EP` mark through the SAME body [`mark`] uses, so the shipped stage
/// reading is byte for byte the one it had before this split existed.
#[inline]
pub fn mark_ep_hold(part: usize) {
    if !fast_on() {
        return;
    }
    if part < N_EP_WINDOWS && ep_windows_on() {
        mark_body_ep_open(part as u8);
    } else {
        mark_body(ST_EP);
    }
}

/// Whether an ep-residual mark may record. The two OPENER marks admit
/// unconditionally (they are the call that opens the window: the stage chain
/// records `ST_EP` here, and that tag is what the window carries either way).
/// Every other mark admits only while an `ST_EP` window is already open, so a
/// stray call site can neither invent a window nor steal time from a stage.
/// Pure, so the rule is pinned by a unit test without a device.
fn ep_mark_admitted(opener: bool, last: Option<u8>) -> bool {
    opener || last == Some(ST_EP as u8)
}

/// The armed body of [`mark_ep_window`]: the capture refusal, the structural
/// hold rule and the event record.
fn mark_body_ep(part: u8) {
    mark_body_ep_at(part, false)
}

/// The armed body of [`mark_ep_hold`]: the same record with the opener
/// admission, i.e. it may open the `ST_EP` window it names.
fn mark_body_ep_open(part: u8) {
    mark_body_ep_at(part, true)
}

fn mark_body_ep_at(part: u8, opener: bool) {
    if part as usize >= N_EP_WINDOWS {
        return;
    }
    if ig_kernels::ep_capture_guard::armed() {
        skip_once("inside_capture", "where=mark_ep_window");
        cancel();
        return;
    }
    REC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(rec) = slot.as_mut() else {
            return;
        };
        // The structural hold rule: the split only cuts windows that the stage
        // chain has opened with ST_EP -- and the two opener marks are the calls
        // that open them, so they admit unconditionally.
        if !ep_mark_admitted(opener, rec.tags.last().copied()) {
            rec.ep_refused = rec.ep_refused.saturating_add(1);
            return;
        }
        let idx = rec.ev.len() as u32;
        match record_event() {
            Ok(e) => {
                rec.tags.push(ST_EP as u8);
                rec.subs.push(SL_NONE);
                rec.pfps.push(PFP_NONE);
                rec.pgts.push(PGT_NONE);
                rec.ffns.push(FFN_NONE);
                rec.ev.push(e);
                rec.ep_marks.push((idx, part));
            }
            Err(()) => rec.bad += 1,
        }
        if rec.track_tail {
            rec.last_mark_host = Some(std::time::Instant::now());
        }
    });
}

/// Record one mark whose window is also a slice of `kv`: the primary tag is
/// `ST_KV` (so `kv_ms` keeps its reading and its window set) and `part` names
/// the slice in [`KV_PART_NAMES`] order. Exactly the same event count as
/// [`mark`]: the sub-tag is one byte beside the primary tag, never a second
/// event, and the disarmed path is the same cached bool.
#[inline]
pub fn mark_kv(part: usize) {
    if !fast_on() || part >= N_KV_PARTS {
        return;
    }
    mark_body_sub(ST_KV, part as u8);
}

// ---------------------------------------------------------------------------
// The kv_rest split (`IG_PREFILL_KV_WINDOWS`, a sub-switch of the stage
// profile): three device windows inside the ONE `ST_KV` window that
// `kv_rest_ms` reports, plus the three host brackets that share its four
// boundaries. See the module doc / the PREFILL_KV_WINDOW_SWITCH block above.
// ---------------------------------------------------------------------------

/// The cached latch of the kv_rest split's own sub-switch
/// (`IG_PREFILL_KV_WINDOWS`). Off unless the value is exactly `1` or `true`;
/// a typo therefore reads as off and is visible in the one arming witness line
/// (`PREFLOW_KV_WINDOW_ARMED`), never as a silently unarmed measurement.
#[inline]
fn kv_windows_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        matches!(
            std::env::var(PREFILL_KV_WINDOW_SWITCH).ok().as_deref(),
            Some("1") | Some("true")
        )
    })
}

/// The once-per-process arming witness: the switch NAME and the value it was
/// read as. Printed only while the stage profile is armed, so a lane without
/// the instrument pays nothing.
fn kv_window_armed_line_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if !kv_windows_on() {
            return;
        }
        eprintln!(
            "ds: {PREFILL_KV_WINDOW_ARMED_LINE} switch={PREFILL_KV_WINDOW_SWITCH}=1 \
             windows={} (device windows on the forward's own stream, no new stream, no \
             synchronisation, no D2H, no kernel; ctrl is the known-zero negative control, pre \
             and idx_tail share their four boundaries with three host brackets; the two added \
             marks repeat the ST_KV tag, so kv_ms / kv_store_ms / kv_mirror_ms / ring_push_ms / \
             kv_rest_ms keep their exact window sets)",
            KV_WINDOW_NAMES.join(",")
        );
    });
}

/// Whether a kv_rest mark may record. The hold mark is the call that OPENS the
/// `ST_KV` window it names (the stage chain records `ST_KV` there), so it
/// admits unconditionally; every other mark admits only while an `ST_KV`
/// window is already open, so a stray call site can neither invent a window nor
/// steal time from a stage this split does not classify. Pure, so the rule is
/// pinned by a unit test without a device.
fn kv_mark_admitted(opener: bool, last: Option<u8>) -> bool {
    opener || last == Some(ST_KV as u8)
}

/// Record one mark that OPENS a kv_rest window: the primary tag stays `ST_KV`
/// (so `kv_ms` keeps its reading and its window set) and `part` names the
/// window in [`KV_WINDOW_NAMES`] order. Exactly the same event count as
/// [`mark`]: one event, one entry in the sparse mark list.
///
/// Disarmed (the default, or any lane without `IG_PREFILL_STAGE_PROFILE`):
/// two cached bool loads and a return -- no event, no clock read, no
/// allocation, no CUDA call.
#[inline]
pub fn mark_kvw(part: usize) {
    if !fast_on() || part >= N_KV_WINDOWS || !kv_windows_on() {
        return;
    }
    mark_body_kvw(part as u8, false);
}

/// The `ST_KV` mark that already opened the kv residual window: with the
/// kv_rest split armed it also opens `ctrl`; with the sub-switch unset it
/// records the plain `ST_KV` mark through the SAME body [`mark`] uses, so the
/// shipped stage reading is byte for byte the one it had before this split
/// existed (the call site replaces `mark(ST_KV)` here).
#[inline]
pub fn mark_kv_hold(part: usize) {
    if !fast_on() {
        return;
    }
    if part < N_KV_WINDOWS && kv_windows_on() {
        mark_body_kvw(part as u8, true);
    } else {
        mark_body(ST_KV);
    }
}

/// Count one recursion launch inside the indexer bracket that is open, and label
/// that bracket as launch-carrying. Rig v2: the CALL SITE calls this once per
/// launch, not once per window, so `idx_launch_n` counts launches (168 per
/// forward on the unarmed arm, 21 on the per-layer arm) while `idx_tail_n`
/// counts the per-layer windows (43). Host-only: no event, no clock read, no
/// CUDA call, no allocation; it bumps one integer and flips one bool in the
/// recorder, so it cannot move any window or any existing field. A no-op while
/// disarmed, and the label is a no-op when the last opened window is not
/// `idx_tail` (it never mislabels a sibling).
#[inline]
pub fn note_kvw_launch() {
    if !fast_on() || !kv_windows_on() {
        return;
    }
    REC.with(|c| {
        if let Some(rec) = c.borrow_mut().as_mut() {
            rec.kvw_launch_cnt = rec.kvw_launch_cnt.saturating_add(1);
            kvw_label_launch(rec);
        }
    });
}

/// Count `n` recursion emits inside the open indexer bracket. Rig v2's second
/// counter: the engine passes the `emit_run(r, pos0)` value it already computes
/// for the same run, so "the work did not change" becomes a counted quantity
/// (both arms must read 5376 on this lane) instead of an argument. Host-only:
/// no event, no clock read, no CUDA call, no allocation.
#[inline]
pub fn note_kvw_emit(n: u32) {
    if !fast_on() || !kv_windows_on() {
        return;
    }
    REC.with(|c| {
        if let Some(rec) = c.borrow_mut().as_mut() {
            rec.kvw_emit_n = rec.kvw_emit_n.saturating_add(u64::from(n));
        }
    });
}

/// Whether the kv_rest split's rig is armed (`IG_PREFILL_KV_WINDOWS`). The
/// engine asks once per layer to decide whether the layer's indexer launches are
/// issued contiguously: the rig's per-layer bracket only tiles `kv_rest` if the
/// window it opens contains nothing but the layer's launches, so with the rig
/// armed both arms group them at the layer's indexer point. With the rig unset
/// this reads false and the shipped per-run interleaving is untouched (byte for
/// byte the pre-commit path).
#[inline]
pub fn kv_windows_armed() -> bool {
    kv_windows_on()
}

/// The recorder-side body of [`note_kvw_launch`]: flip the launch label of the
/// window that was just opened, and only when that window is `idx_tail` (a
/// sibling's label is never touched). Split out so the rule is pinned by a unit
/// test without a device.
fn kvw_label_launch(rec: &mut Recorder) {
    if let Some(last) = rec.kvw_marks.last_mut() {
        if last.1 as usize == KVW_IDX {
            last.2 = true;
        }
    }
}

/// The armed body of [`mark_kvw`] / [`mark_kv_hold`]: the capture refusal, the
/// structural hold rule and the event record.
fn mark_body_kvw(part: u8, opener: bool) {
    if part as usize >= N_KV_WINDOWS {
        return;
    }
    if ig_kernels::ep_capture_guard::armed() {
        skip_once("inside_capture", "where=mark_kvw");
        cancel();
        return;
    }
    REC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(rec) = slot.as_mut() else {
            return;
        };
        // The structural hold rule: the split only cuts windows the stage chain
        // has opened with ST_KV -- and the hold mark is the call that opens the
        // one it names, so it admits unconditionally.
        if !kv_mark_admitted(opener, rec.tags.last().copied()) {
            rec.kvw_refused = rec.kvw_refused.saturating_add(1);
            return;
        }
        let idx = rec.ev.len() as u32;
        match record_event() {
            Ok(e) => {
                rec.tags.push(ST_KV as u8);
                rec.subs.push(SL_NONE);
                rec.pfps.push(PFP_NONE);
                rec.pgts.push(PGT_NONE);
                rec.ffns.push(FFN_NONE);
                rec.ev.push(e);
                rec.kvw_marks.push((idx, part, false));
            }
            Err(()) => rec.bad += 1,
        }
        if rec.track_tail {
            rec.last_mark_host = Some(std::time::Instant::now());
        }
    });
}

/// The kv_rest split's host stamp: `Some` only while the split is armed AND a
/// prefill forward's recorder is installed on this thread, i.e. exactly the
/// window in which the four bracket boundaries belong to a `PREFLOW_STAGE`
/// line. Every other path -- the disarmed lane, a decode step, a captured
/// forward -- is two cached bool loads and NO clock read.
#[inline]
pub fn kv_stamp() -> Option<std::time::Instant> {
    if !fast_on() || !kv_windows_on() {
        return None;
    }
    REC.with(|c| {
        if c.borrow().is_some() {
            Some(std::time::Instant::now())
        } else {
            None
        }
    })
}

/// Close one kv_rest host bracket (`ctrl`, `pre` or `idx_tail`) from the two
/// boundary stamps it shares with the device window. A None stamp (disarmed, no
/// forward open, a decode step) does nothing at all, and an out-of-range part
/// accumulates nothing instead of panicking a run. Host work only: no event, no
/// stream call, no allocation.
#[inline]
pub fn kv_lap(part: usize, t0: Option<std::time::Instant>, t1: Option<std::time::Instant>) {
    let (Some(t0), Some(t1)) = (t0, t1) else {
        return;
    };
    if part >= N_KV_WINDOWS {
        return;
    }
    let ns = dur_ns(t1.saturating_duration_since(t0));
    REC.with(|c| {
        if let Some(rec) = c.borrow_mut().as_mut() {
            rec.kvw_host_ns[part] = rec.kvw_host_ns[part].saturating_add(ns);
        }
    });
}

// ---------------------------------------------------------------------------
// The attn split (`IG_PREFILL_ATTN_WINDOWS`): the six windows that tile the ONE
// `attn` field. See the [`PREFILL_ATTN_WINDOW_SWITCH`] block above for the
// boundaries, the hazard and the two rungs.
// ---------------------------------------------------------------------------

/// Record one mark that OPENS an attn window: the primary tag stays `ST_ATTN`
/// (so `attn_ms` keeps its reading and its window set -- the window is the SAME
/// window, only its part byte changed) and `part` names it in
/// [`ATTN_WINDOW_NAMES`] order. Replaces `mark(ST_ATTN)` at the three call sites
/// that already existed, so it adds no event: with the sub-switch unset it
/// records the plain `ST_ATTN` mark through the SAME body [`mark`] uses, which
/// keeps the shipped path byte for byte (`SL_NONE` part, one event, same order).
///
/// Disarmed: one cached bool load and a return, exactly like [`mark`].
#[inline]
pub fn mark_attn_hold(part: usize) {
    if !fast_on() {
        return;
    }
    if attn_windows_on() && attn_win_index(part as u8).is_some() {
        mark_body_attn(part as u8, true);
    } else {
        mark_body(ST_ATTN);
    }
}

/// Record one of the three ADDED L1 marks (`ctrl`, `comp`, `post`): the primary
/// tag stays `ST_ATTN`, so the window it opens is still attn and the six parts
/// keep tiling the field. Records only at L1 (the rung that pays the three events
/// per layer) and only while an `attn` window is already open (the structural
/// hold rule), so a stray call site can neither invent a window nor steal time
/// from another stage. At L0a and while unarmed this is two cached bool loads.
#[inline]
pub fn mark_attn_window(part: usize) {
    if !fast_on() || !attn_l1() {
        return;
    }
    if attn_win_index(part as u8).is_none() {
        return;
    }
    mark_body_attn(part as u8, false);
}

/// The armed body of [`mark_attn_hold`] / [`mark_attn_window`]: the capture
/// refusal, the structural hold rule and the event record.
fn mark_body_attn(part: u8, opener: bool) {
    if attn_win_index(part).is_none() {
        return;
    }
    if ig_kernels::ep_capture_guard::armed() {
        skip_once("inside_capture", "where=mark_attn");
        cancel();
        return;
    }
    REC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(rec) = slot.as_mut() else {
            return;
        };
        // The structural hold rule: the three existing marks are the calls that
        // OPEN the attn window they name, so they admit unconditionally; the
        // added L1 marks admit only inside an attn window.
        if !attn_mark_admitted(opener, rec.tags.last().copied()) {
            rec.attn_refused = rec.attn_refused.saturating_add(1);
            return;
        }
        match record_event() {
            Ok(e) => {
                rec.tags.push(ST_ATTN as u8);
                rec.subs.push(part);
                rec.pfps.push(PFP_NONE);
                rec.pgts.push(PGT_NONE);
                rec.ffns.push(FFN_NONE);
                rec.ev.push(e);
            }
            Err(()) => rec.bad += 1,
        }
        if rec.track_tail {
            rec.last_mark_host = Some(std::time::Instant::now());
        }
    });
}

/// The attn split's host stamp: `Some` only at L1 AND with a prefill forward's
/// recorder installed on this thread, i.e. exactly the window in which the two
/// bracket boundaries belong to a `PREFLOW_STAGE` line. Every other path -- the
/// disarmed lane, L0a (0 new clock reads by contract), a decode step, a captured
/// forward -- is two cached bool loads and NO clock read.
#[inline]
pub fn attn_stamp() -> Option<std::time::Instant> {
    if !fast_on() || !attn_l1() {
        return None;
    }
    REC.with(|c| {
        if c.borrow().is_some() {
            Some(std::time::Instant::now())
        } else {
            None
        }
    })
}

/// Remember the opening stamp of the `call` bracket so the callee that owns the
/// page-row build can close the head half without receiving the caller's local
/// stamp through its (already long) argument list. Call only with the instant
/// returned by [`attn_stamp`] at the bracket's opening; `None` (unarmed, L0a,
/// no forward recorder) is a no-op.
#[inline]
pub fn attn_call_open(t0: Option<std::time::Instant>) {
    let Some(t0) = t0 else { return; };
    REC.with(|c| {
        if let Some(rec) = c.borrow_mut().as_mut() {
            rec.attn_call_open = Some(t0);
            rec.attn_call_head_end = None;
        }
    });
}

/// Close the head half of the `call` bracket at the boundary between the
/// page-row build / four staged uploads and the FMHA launch. This is the ONE
/// clock read the split adds per call (the opening and closing stamps already
/// existed); it adds no event, no device mark, no stream call and no allocation.
/// It is a no-op while unarmed, at L0a, with no prefill recorder, or when no
/// `call` bracket is open, so a decode-side invocation can never invent a split.
#[inline]
pub fn attn_call_head() {
    if !fast_on() || !attn_l1() {
        return;
    }
    let open = REC.with(|c| c.borrow().as_ref().is_some_and(|r| r.attn_call_open.is_some()));
    if !open {
        return;
    }
    attn_call_head_at(std::time::Instant::now());
}

/// The accumulation half of [`attn_call_head`], split out so the arithmetic is
/// unit-testable without the L1 env switch (the test process cannot arm it) and
/// without a device. A boundary with no open bracket accumulates nothing.
fn attn_call_head_at(t1: std::time::Instant) {
    REC.with(|c| {
        if let Some(rec) = c.borrow_mut().as_mut() {
            if let Some(t0) = rec.attn_call_open.take() {
                let ns = dur_ns(t1.saturating_duration_since(t0));
                rec.attn_call_split_ns[ATTN_CALL_HEAD] =
                    rec.attn_call_split_ns[ATTN_CALL_HEAD].saturating_add(ns);
                rec.attn_call_head_end = Some(t1);
                rec.attn_call_split_n = rec.attn_call_split_n.saturating_add(1);
            }
        }
    });
}

/// Close one attn host bracket (`comp` or `call`) from the two boundary stamps it
/// shares with the device window, so `device - host` per window is the lag delta
/// of that interval. A None stamp (unarmed, L0a, no forward open, a decode step)
/// does nothing at all, and a `part` that names no attn window accumulates
/// nothing instead of panicking a run. Host work only: no event, no stream call,
/// no allocation.
#[inline]
pub fn attn_lap(part: usize, t0: Option<std::time::Instant>, t1: Option<std::time::Instant>) {
    let (Some(t0), Some(t1)) = (t0, t1) else {
        return;
    };
    // The byte is translated through the SAME table the accumulation reads, so a
    // bracket can never be charged to a sibling window (or to a companion slice
    // index): the mapping exists in exactly one place.
    let Some(k) = attn_win_index(part as u8) else {
        return;
    };
    let ns = dur_ns(t1.saturating_duration_since(t0));
    REC.with(|c| {
        if let Some(rec) = c.borrow_mut().as_mut() {
            rec.attn_host_ns[k] = rec.attn_host_ns[k].saturating_add(ns);
            if part == ATTN_CALL {
                // The bracket is closed: no split may survive it. When the
                // page-row builder recorded the head boundary, close the tail
                // with the SAME closing stamp the total bracket uses, so
                // head + tail tile host_call exactly (the split adds no second
                // closing clock). A per-token call records no boundary and
                // leaves both halves at zero; host_split_n says so on the line.
                rec.attn_call_open = None;
                if let Some(mid) = rec.attn_call_head_end.take() {
                    let tail = dur_ns(t1.saturating_duration_since(mid));
                    rec.attn_call_split_ns[ATTN_CALL_TAIL] =
                        rec.attn_call_split_ns[ATTN_CALL_TAIL].saturating_add(tail);
                }
            }
        }
    });
}

/// Record one mark whose window is also a slice of `prologue_final`: the
/// primary tag is `ST_PF` (so `prologue_final_ms` keeps its reading and its
/// window set) and `part` names the slice in [`PF_PART_NAMES`] order. Exactly
/// the same event count as [`mark`], and the disarmed path is the same cached
/// bool.
#[inline]
pub fn mark_pf(part: usize) {
    if !fast_on() || part >= N_PF_PARTS {
        return;
    }
    mark_body_sub(ST_PF, part as u8);
}

/// Record one mark INSIDE the `pf_prologue` slice: the primary tag is `ST_PF`
/// and the primary slice is `PF_PROLOGUE` (so `pf_prologue_ms`, the PF block and
/// every stage keep their readings), and `part` names the pf_prologue part in
/// [`PFP_PART_NAMES`] order. Same event count as [`mark`]: the part is one byte
/// beside the primary tag, never a second event.
///
/// The recorder latches the split to the chain's opening window: every call
/// reached after the first dense mark (i.e. a later block's own prologue) is a
/// no-op, so a multi-block forward cannot charge a later block to the opening
/// window. That is why the call sites are unconditional.
#[inline]
pub fn mark_pfp(part: usize) {
    if !fast_on() || part >= N_PFP_PARTS {
        return;
    }
    mark_body_pfp(part as u8);
}

/// Record one mark INSIDE the `pfp_pgt` part: the primary tag stays `ST_PF`,
/// the primary slice stays `PF_PROLOGUE` and the pf_prologue part stays
/// `PFP_PGT` (so `pfp_pgt_ms`, `pf_prologue_ms`, the PF block and every stage
/// keep their readings), and `part` names the pgt part in [`PGT_PART_NAMES`]
/// order. Same event count as `mark`: the part is one byte beside the primary
/// tag, never a second event, and the disarmed path is the same cached bool.
///
/// The recorder latches twice: the `pfp_open` latch shared with `mark_pfp` (no
/// mark after the first dense mark records, so a later block's prologue cannot
/// be charged here) and the structural `PFP_PGT` guard in
/// [`mark_body_pgt`] (a mark outside the pgt window records nothing, so this
/// split can never move the part it classifies). That is why the call sites are
/// unconditional.
#[inline]
pub fn mark_pgt(part: usize) {
    if !fast_on() || part >= N_PGT_PARTS {
        return;
    }
    mark_body_pgt(part as u8);
}

/// Record one mark inside the `pfp_pgt` part whose window carries NO pgt part:
/// the remainder of the split (`pgt_rem_ms`). The dense grow is closed with it so
/// that the `comp5b_ensure` between the grow and the preparation cannot be
/// charged to the grow, and the pgt window's own closing cut keeps it too.
#[inline]
pub fn mark_pgt_rem() {
    if !fast_on() {
        return;
    }
    mark_body_pgt(PGT_NONE);
}

/// Record one mark INSIDE the `ffn` part: the primary tag stays `ST_FFN` (so
/// `ffn_ms`, `other_ms` and the five named stages keep their readings) and
/// `part` names the ffn part in [`FFN_PART_NAMES`] order. Same event count as
/// [`mark`]: the part is one byte beside the primary tag, never a second event,
/// and the disarmed path is the same cached bool.
///
/// The window that opens carries the part, so the five parts tile the ffn window
/// from its existing opening mark to its existing closing mark. The recorder
/// latches nothing here: the call sites are inside one window per layer, so a
/// stray call in another stage can only be caught by `ffn_closes()` (the part
/// sum would exceed `ffn`), never silently absorbed.
#[inline]
pub fn mark_ffn(part: usize) {
    if !fast_on() || part >= N_FFN_PARTS {
        return;
    }
    mark_body_ffn(part as u8);
}

/// Open a companion slice: the event keeps the tag of the mark that opened the
/// window it lands in (the hold rule), so the window stays charged to the stage
/// or part that already owned it and only a SECOND counter, `sl_ns[slice]`,
/// moves. Measured once per forward (the recorder latches); a slice that is
/// already open or already measured is a no-op, so a per-group or per-block call
/// site cannot count it twice.
#[inline]
pub fn mark_slice(slice: usize) {
    if !fast_on() || slice >= N_SL {
        return;
    }
    mark_body_hold(Some(slice as u8));
}

/// Close the open companion slice. Also a hold mark (same primary tag); a no-op
/// when no slice is open.
#[inline]
pub fn mark_slice_end() {
    if !fast_on() {
        return;
    }
    mark_body_hold(None);
}

/// The layer-entry dense mark. On the forward's FIRST occurrence it also names
/// the first-dense companion slice (SL_FIRST_DENSE in SL_NAMES order), so the
/// layer-0 dense window is measured without moving `dense_ms`; every later
/// layer records the plain dense mark.
#[inline]
pub fn mark_first_dense() {
    if !fast_on() {
        return;
    }
    mark_body_first_dense();
}

/// The armed body of [`mark`] / [`mark_kv`] / [`mark_pf`]: the capture refusal
/// and the event record. Split out so the tests can pin the refusal (the switch
/// cannot be armed inside the test process).
fn mark_body(tag: usize) {
    mark_body_sub(tag, KV_NONE);
}

/// The armed body of [`mark_pfp`]: the capture refusal, the opening-window latch
/// and the event record. The window keeps `ST_PF` / `PF_PROLOGUE`, so nothing an
/// existing field reads moves; only the third byte does.
fn mark_body_pfp(part: u8) {
    if ig_kernels::ep_capture_guard::armed() {
        skip_once("inside_capture", "where=mark_pfp");
        cancel();
        return;
    }
    REC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(rec) = slot.as_mut() else {
            return;
        };
        // The opening-window latch: the split measures the chain's first prologue
        // only. A later block's prologue belongs to the stage that owns that
        // part of the layer loop, and moving it here would change a reading.
        if !rec.pfp_open {
            return;
        }
        match record_event() {
            Ok(e) => {
                rec.tags.push(ST_PF as u8);
                rec.subs.push(PF_PROLOGUE as u8);
                rec.pfps.push(part);
                rec.pgts.push(PGT_NONE);
                rec.ffns.push(FFN_NONE);
                rec.ev.push(e);
            }
            Err(()) => rec.bad += 1,
        }
        if rec.track_tail {
            rec.last_mark_host = Some(std::time::Instant::now());
        }
    });
}

/// Whether a pgt mark may record: the opening-window latch must still be open
/// (no dense mark seen yet) and the window the mark lands in must be the
/// `PFP_PGT` part. Pure, so the rule is pinned by a unit test without a device
/// (an event needs one), and it is what makes "the pgt split never moves
/// `pfp_pgt`" a structural property: a stray pgt mark records nothing instead of
/// re-labelling someone else's window as part of `pfp_pgt`.
fn pgt_mark_admitted(pfp_open: bool, last_pfp: Option<u8>) -> bool {
    pfp_open && last_pfp == Some(PFP_PGT as u8)
}

/// The armed body of [`mark_pgt`]: the capture refusal, the same opening-window
/// latch as [`mark_body_pfp`], and the structural guard that makes "this split
/// never moves `pfp_pgt`" a property instead of a promise: a pgt mark only
/// records while the window it lands in is the `PFP_PGT` part, i.e. while the
/// last recorded pf_prologue part is `PFP_PGT`. A mark reached anywhere else is
/// a no-op, so a stray call site can neither invent a part nor inflate the
/// `pfp_pgt` it classifies.
fn mark_body_pgt(part: u8) {
    if ig_kernels::ep_capture_guard::armed() {
        skip_once("inside_capture", "where=mark_pgt");
        cancel();
        return;
    }
    REC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(rec) = slot.as_mut() else {
            return;
        };
        // The opening-window latch, shared with the pf_prologue split, plus the
        // structural "inside the pgt part" rule (see the doc comment above).
        if !pgt_mark_admitted(rec.pfp_open, rec.pfps.last().copied()) {
            return;
        }
        match record_event() {
            Ok(e) => {
                rec.tags.push(ST_PF as u8);
                rec.subs.push(PF_PROLOGUE as u8);
                rec.pfps.push(PFP_PGT as u8);
                rec.pgts.push(part);
                rec.ffns.push(FFN_NONE);
                rec.ev.push(e);
            }
            Err(()) => rec.bad += 1,
        }
        if rec.track_tail {
            rec.last_mark_host = Some(std::time::Instant::now());
        }
    });
}

/// The armed body of [`mark_ffn`]: the capture refusal and the event record. The
/// window keeps `ST_FFN`, so nothing an existing field reads moves; only the
/// fifth byte does.
fn mark_body_ffn(part: u8) {
    if ig_kernels::ep_capture_guard::armed() {
        skip_once("inside_capture", "where=mark_ffn");
        cancel();
        return;
    }
    REC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(rec) = slot.as_mut() else {
            return;
        };
        match record_event() {
            Ok(e) => {
                rec.tags.push(ST_FFN as u8);
                rec.subs.push(SL_NONE);
                rec.pfps.push(PFP_NONE);
                rec.pgts.push(PGT_NONE);
                rec.ffns.push(part);
                rec.ev.push(e);
            }
            Err(()) => rec.bad += 1,
        }
        if rec.track_tail {
            rec.last_mark_host = Some(std::time::Instant::now());
        }
    });
}

/// The armed body of [`mark_slice`] / [`mark_slice_end`]: the capture refusal,
/// the hold rule (the primary tag is the enclosing window's) and the latch.
fn mark_body_hold(sub: Option<u8>) {
    if ig_kernels::ep_capture_guard::armed() {
        skip_once("inside_capture", "where=mark_slice");
        cancel();
        return;
    }
    REC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(rec) = slot.as_mut() else {
            return;
        };
        // The hold rule: with no window open there is nothing to slice, so the
        // mark records nothing rather than inventing a stage.
        let Some(&tag) = rec.tags.last() else {
            return;
        };
        match sub {
            Some(s) => {
                if rec.sl_open.is_some() || rec.sl_seen[s as usize] {
                    return;
                }
                rec.sl_open = Some(s);
                rec.sl_seen[s as usize] = true;
            }
            None => {
                if rec.sl_open.take().is_none() {
                    return;
                }
            }
        }
        match record_event() {
            Ok(e) => {
                rec.tags.push(tag);
                rec.subs.push(sub.unwrap_or(SL_NONE));
                rec.pfps.push(PFP_NONE);
                rec.pgts.push(PGT_NONE);
                rec.ffns.push(FFN_NONE);
                rec.ev.push(e);
            }
            Err(()) => rec.bad += 1,
        }
        if rec.track_tail {
            rec.last_mark_host = Some(std::time::Instant::now());
        }
    });
}

/// The armed body of [`mark_first_dense`]: the plain dense mark, except on the
/// forward's first call, which carries the first-dense companion slice.
fn mark_body_first_dense() {
    // One borrow: the latch is taken and set under the same lock, so the slice
    // can never be consumed twice, and a forward without a recorder simply
    // falls through to the plain mark (which is inert).
    let first = REC.with(|cell| {
        let mut slot = cell.borrow_mut();
        match slot.as_mut() {
            Some(rec) if !rec.sl_seen[SL_FIRST_DENSE] => {
                rec.sl_seen[SL_FIRST_DENSE] = true;
                true
            }
            _ => false,
        }
    });
    if first {
        mark_body_sub(ST_DENSE, SL_FIRST_DENSE as u8);
    } else {
        mark_body_sub(ST_DENSE, KV_NONE);
    }
}

fn mark_body_sub(tag: usize, sub: u8) {
    if tag >= N_TAGS {
        return;
    }
    if ig_kernels::ep_capture_guard::armed() {
        skip_once("inside_capture", "where=mark");
        cancel();
        return;
    }
    REC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(rec) = slot.as_mut() else {
            return;
        };
        match record_event() {
            Ok(e) => {
                rec.tags.push(tag as u8);
                rec.subs.push(sub);
                rec.pfps.push(PFP_NONE);
                rec.pgts.push(PGT_NONE);
                rec.ffns.push(FFN_NONE);
                rec.ev.push(e);
            }
            Err(()) => rec.bad += 1,
        }
        // The chain's opening window ends at the first dense mark (the layer-0
        // layer entry): the pf_prologue split stops recording there, so every
        // later block's prologue stays charged to the stage that owns it.
        if tag == ST_DENSE {
            rec.pfp_open = false;
        }
        if rec.track_tail {
            rec.last_mark_host = Some(std::time::Instant::now());
        }
    });
}

/// Test entry points: the armed bodies, reachable without the switch so the
/// order/additivity and the capture refusal are pinned by unit tests (a device
/// is still required to record an event, which is why the capture tests arm the
/// guard and never reach `install`).
#[cfg(test)]
fn begin_batch_test<I: Iterator<Item = usize>>(lens: I) -> Res<Option<StageScope>> {
    begin_batch_body(lens)
}

#[cfg(test)]
fn mark_test(tag: usize) {
    mark_body(tag);
}

#[cfg(test)]
fn mark_kv_test(part: usize) {
    mark_body_sub(ST_KV, part as u8);
}

#[cfg(test)]
fn mark_pf_test(part: usize) {
    mark_body_sub(ST_PF, part as u8);
}

#[cfg(test)]
fn mark_pfp_test(part: usize) {
    mark_body_pfp(part as u8);
}

#[cfg(test)]
fn mark_pgt_test(part: usize) {
    mark_body_pgt(part as u8);
}

#[cfg(test)]
fn mark_ffn_test(part: usize) {
    mark_body_ffn(part as u8);
}

#[cfg(test)]
fn mark_slice_test(slice: usize) {
    mark_body_hold(Some(slice as u8));
}

#[cfg(test)]
fn mark_slice_end_test() {
    mark_body_hold(None);
}

#[cfg(test)]
fn mark_first_dense_test() {
    mark_body_first_dense();
}

/// Seed a recorder without a device: the switch cannot be armed inside the test
/// process and an event needs a device, so the ep split's host brackets are
/// pinned against a recorder that owns no event (finish_inner is not called).
#[cfg(test)]
fn test_install_recorder(n_seq: usize) {
    REC.with(|c| *c.borrow_mut() = Some(Recorder::new(n_seq, false)));
}

/// The warm role of this thread's recorder (test-visible; false while no
/// recorder is installed).
#[cfg(test)]
fn test_recorder_is_warm() -> bool {
    REC.with(|c| c.borrow().as_ref().is_some_and(|r| r.warm))
}

/// The four ep parts accumulated on this thread's recorder (test-visible; all
/// zeros while no recorder is installed).
#[cfg(test)]
fn test_ep_parts() -> [u64; N_EP_PARTS] {
    REC.with(|c| c.borrow().as_ref().map_or([0; N_EP_PARTS], |r| r.ep_ns))
}

/// The three kv_rest host brackets accumulated on this thread's recorder
/// (test-visible; all zeros while no recorder is installed).
#[cfg(test)]
fn test_kv_host() -> [u64; N_KV_WINDOWS] {
    REC.with(|c| c.borrow().as_ref().map_or([0; N_KV_WINDOWS], |r| r.kvw_host_ns))
}

/// Marks the attn split refused on this thread's recorder (test-visible; 0 while
/// no recorder is installed).
#[cfg(test)]
fn test_attn_refused() -> u32 {
    REC.with(|c| c.borrow().as_ref().map_or(0, |r| r.attn_refused))
}

/// The two attn host brackets accumulated on this thread's recorder
/// (test-visible; all zeros while no recorder is installed).
#[cfg(test)]
fn test_attn_host() -> [u64; N_ATTN_WINDOWS] {
    REC.with(|c| {
        c.borrow()
            .as_ref()
            .map_or([0; N_ATTN_WINDOWS], |r| r.attn_host_ns)
    })
}

/// The two host-only halves of the `call` bracket and the number of brackets
/// that recorded the boundary (test-visible; zeros while no recorder is
/// installed).
#[cfg(test)]
fn test_attn_call_split() -> ([u64; N_ATTN_HOST_SPLIT], u32) {
    REC.with(|c| {
        c.borrow().as_ref().map_or(([0; N_ATTN_HOST_SPLIT], 0), |r| {
            (r.attn_call_split_ns, r.attn_call_split_n)
        })
    })
}

/// Push one kv_rest marker onto a fresh recorder and run the launch labeler, so
/// the "only idx_tail is labelled" rule is pinned without a device.
#[cfg(test)]
fn test_kv_label(part: u8) -> Option<bool> {
    let mut rec = Recorder::new(1, false);
    rec.kvw_marks.push((7, part, false));
    kvw_label_launch(&mut rec);
    rec.kvw_marks.last().map(|m| m.2)
}

/// Count one layer entry (the layers field of the line).
#[inline]
pub fn note_layer() {
    if !fast_on() {
        return;
    }
    REC.with(|cell| {
        if let Some(rec) = cell.borrow_mut().as_mut() {
            rec.layers += 1;
        }
    });
}

// ---------------------------------------------------------------------------
// The ep split: host-wall brackets of the ep cycle (disp_issue, disp_wait,
// comb_issue, comb_wait), recorded from the DeepEP device hook. See the module
// doc for the boundaries, the device-vs-host classification and the
// inseparables.
// ---------------------------------------------------------------------------

/// The ep split's host stamp: Some only while the switch is armed AND a prefill
/// forward's recorder is installed on this thread, i.e. exactly the window in
/// which the DeepEP device hook's brackets belong to a PREFLOW_STAGE line. The
/// disarmed path -- and every decode step, every serial-lane forward and every
/// captured forward -- is one cached bool load and NO clock read.
#[inline]
pub fn ep_stamp() -> Option<std::time::Instant> {
    if !fast_on() {
        return None;
    }
    REC.with(|c| {
        if c.borrow().is_some() {
            Some(std::time::Instant::now())
        } else {
            None
        }
    })
}

/// Close one ep-split part (EP_DISP_ISSUE, EP_DISP_WAIT, EP_COMB_ISSUE,
/// EP_COMB_WAIT). A None stamp (disarmed, no forward open, a decode step) does
/// nothing at all, and an out-of-range part accumulates nothing instead of
/// panicking a run. Host work only: no event, no stream call, no allocation, so
/// the bracket is capture-legal by construction -- a captured forward still prints
/// no line, because its recorder is dropped by the first refused mark.
#[inline]
pub fn ep_lap(part: usize, t0: Option<std::time::Instant>) {
    let Some(t0) = t0 else {
        return;
    };
    if part >= N_EP_PARTS {
        return;
    }
    let ns = dur_ns(t0.elapsed());
    REC.with(|c| {
        if let Some(rec) = c.borrow_mut().as_mut() {
            rec.ep_ns[part] = rec.ep_ns[part].saturating_add(ns);
        }
    });
}

/// The reading rule of the ep-residual line, printed as that line's own tail so
/// the labels can never be quoted without it.
pub const PREFILL_EP_WINDOW_NOTE: &str = "device windows of ONE forward on the forward's \
own stream: one timing event per window edge, no new stream, no synchronisation, no D2H, so \
the shipped path issues nothing new while the switch is unset; w1 is the known-zero negative \
control -- two adjacent marks with no enqueue between them, so its reading is the \
event-record floor and a value above 0.010 ms per layer voids the run; the four \
bracket-aligned windows are w2=disp_issue w3=disp_wait w6=comb_issue w7=comb_wait, so \
device-minus-host per window is the lag delta of that interval; tile_ms and rem_ms are the \
two closure checks of the split, and a rem_ms outside 0.010 ms means the marks did not tile \
the ep windows on this lane";

/// The ep-RESIDUAL split's line: the nine device windows of one forward, the
/// four host brackets they are read against, and the two closure identities.
/// Pure (numbers in, string out), so the arithmetic is pinned by a unit test
/// without a device.
///
/// `tile_ms` = sum(device) - `ep`: zero when the marks tile the two ep windows
/// exactly (they do on the lane this split was built for, by construction -- the
/// phase_a-end and chain-exit marks are the window edges).
/// `rem_ms` = sum(device) - sum(the four host brackets) - `ep_rem`: zero when
/// the split closes. A non-zero `rem_ms` inside 0.010 ms is printing rounding;
/// outside it, the marks did not tile (a hook branch that did not run, a lane
/// without the brackets) and the split refuses to pretend otherwise.
fn ep_window_text(
    w_ns: &[u64; N_EP_WINDOWS],
    host_ns: &[u64; N_EP_PARTS],
    ep_ns: u64,
    ep_rem_ns: u64,
    marks: u32,
    refused: u32,
    layers: u32,
    warm: bool,
) -> String {
    let sum_dev: u64 = w_ns.iter().fold(0u64, |a, v| a.saturating_add(*v));
    let brackets: u64 = host_ns.iter().fold(0u64, |a, v| a.saturating_add(*v));
    let ms = |ns: i128| ns as f64 / 1e6;
    let tile = i128::from(sum_dev) - i128::from(ep_ns);
    let rem = i128::from(sum_dev) - i128::from(brackets) - i128::from(ep_rem_ns);
    let mut s = String::with_capacity(1200);
    s.push_str(&format!(
        "ds: {PREFILL_EP_WINDOW_LINE} forwards=1 warm={} layers={} marks={} refused={} \
         names={}",
        u8::from(warm),
        layers,
        marks,
        refused,
        EP_WINDOW_NAMES.join(",")
    ));
    for (i, v) in w_ns.iter().enumerate() {
        s.push_str(&format!(" w{i}_ms={:.6}", ms(i128::from(*v))));
    }
    s.push_str(&format!(
        " sum_dev_ms={:.6} brackets_ms={:.6} ep_ms={:.6} ep_rem_ms={:.6} tile_ms={:.6} \
         rem_ms={:.6} host_disp_issue_ms={:.6} host_disp_wait_ms={:.6} \
         host_comb_issue_ms={:.6} host_comb_wait_ms={:.6} ({PREFILL_EP_WINDOW_NOTE})",
        ms(i128::from(sum_dev)),
        ms(i128::from(brackets)),
        ms(i128::from(ep_ns)),
        ms(i128::from(ep_rem_ns)),
        ms(tile),
        ms(rem),
        ms(i128::from(host_ns[EP_DISP_ISSUE])),
        ms(i128::from(host_ns[EP_DISP_WAIT])),
        ms(i128::from(host_ns[EP_COMB_ISSUE])),
        ms(i128::from(host_ns[EP_COMB_WAIT]))
    ));
    s
}

/// The reading rule of the kv_rest-split line, printed as that line's own tail
/// so the labels can never be quoted without it.
pub const PREFILL_KV_WINDOW_NOTE: &str = "RIG V2, one bracket per LAYER: the three device \
windows that tile the one kv residual window of every layer (43 on this model): one timing \
event per window edge on the forward's own stream, no new stream, no synchronisation, no D2H, \
no kernel beyond the two marks per layer, so the shipped path issues nothing new while the \
switch is unset; ctrl is the known-zero negative control (two adjacent marks with no enqueue \
between them, so its reading is the event-record floor and a value above 0.010 ms per window \
voids the run), pre and idx_tail share their four boundaries with three host brackets, so \
device-minus-host per window is the lag delta of that interval; idx_launch_n counts LAUNCHES \
issued into the indexer windows at the call site (168 per forward on the unarmed arm, 21 on \
the per-layer arm) and idx_emit_n counts the engine's own emit_run schedule (5376 either way), \
so the shape changed and the work did not; idx_launch_ms/idx_idle_ms are the device time of \
the labelled / unlabelled windows; rem_ms = kv_rest - sum(the three) is printed SIGNED, and a \
value outside 0.010 ms means the marks did not tile this lane";

/// The kv_rest split's line: the three device windows of one forward, their host
/// brackets, the indexer window's launch/no-launch sub-populations, the two rig
/// v2 counters (launches issued, emits scheduled), and the closure residue.
/// Pure (numbers in, string out), so the arithmetic is pinned by a unit test
/// without a device.
///
/// `rem_ms` = `kv_rest` - sum(device). It is SIGNED on purpose: a residue above
/// the window (the marks did not tile, or a kv window outside this bracket was
/// charged to the residual) must read negative instead of saturating to a
/// reassuring zero. Inside 0.010 ms it is the cut rounding of the two added
/// marks; outside it, the split refuses to pretend it closed.
#[allow(clippy::too_many_arguments)]
fn kv_window_text(
    w_ns: &[u64; N_KV_WINDOWS],
    win_n: &[u32; N_KV_WINDOWS],
    launch_ns: &[u64; N_KV_WINDOWS],
    launch_win_n: &[u32; N_KV_WINDOWS],
    launch_cnt: u32,
    emit_n: u64,
    host_ns: &[u64; N_KV_WINDOWS],
    kv_rest_ns: u64,
    marks: u32,
    refused: u32,
    layers: u32,
    warm: bool,
) -> String {
    let sum_dev: u64 = w_ns.iter().fold(0u64, |a, v| a.saturating_add(*v));
    let brackets: u64 = host_ns.iter().fold(0u64, |a, v| a.saturating_add(*v));
    let ms = |ns: i128| ns as f64 / 1e6;
    let rem = i128::from(kv_rest_ns) - i128::from(sum_dev);
    let idx_idle_ms = i128::from(w_ns[KVW_IDX]) - i128::from(launch_ns[KVW_IDX]);
    let idle_n = win_n[KVW_IDX].saturating_sub(launch_win_n[KVW_IDX]);
    let mut s = String::with_capacity(1500);
    s.push_str(&format!(
        "ds: {PREFILL_KV_WINDOW_LINE} forwards=1 warm={} layers={} marks={} refused={} names={}",
        u8::from(warm),
        layers,
        marks,
        refused,
        KV_WINDOW_NAMES.join(",")
    ));
    for (i, v) in w_ns.iter().enumerate() {
        s.push_str(&format!(
            " {}_ms={:.6} {}_n={}",
            KV_WINDOW_NAMES[i],
            ms(i128::from(*v)),
            KV_WINDOW_NAMES[i],
            win_n[i]
        ));
    }
    s.push_str(&format!(
        " idx_launch_ms={:.6} idx_launch_n={} idx_emit_n={} idx_idle_ms={:.6} idx_idle_n={} \
         sum_dev_ms={:.6} kv_rest_ms={:.6} rem_ms={:.6} host_ctrl_ms={:.6} host_pre_ms={:.6} \
         host_idx_tail_ms={:.6} brackets_ms={:.6} ({PREFILL_KV_WINDOW_NOTE})",
        ms(i128::from(launch_ns[KVW_IDX])),
        launch_cnt,
        emit_n,
        ms(idx_idle_ms),
        idle_n,
        ms(i128::from(sum_dev)),
        ms(i128::from(kv_rest_ns)),
        ms(rem),
        ms(i128::from(host_ns[KVW_CTRL])),
        ms(i128::from(host_ns[KVW_PRE])),
        ms(i128::from(host_ns[KVW_IDX])),
        ms(i128::from(brackets))
    ));
    s
}

// ---------------------------------------------------------------------------
// The attn split's line (see the [`PREFILL_ATTN_WINDOW_SWITCH`] block above).
// ---------------------------------------------------------------------------

/// The reading rule of the attn line, printed as that line's own tail so the
/// labels can never be quoted without it.
pub const PREFILL_ATTN_WINDOW_NOTE: &str = "the SIX windows that tile the ONE attn field of one forward, on the forward's own stream: prep (layer-front host bookkeeping; at L0a this window IS the whole layer front, because ctrl/comp/post did not record), ctrl (the NEGATIVE CONTROL: two adjacent event records with no enqueue between them, so a per-window value above 0.010 ms voids the run), comp (the compressor: the per-run emit_prefill_span launches plus the one emit_postprocess; EMPTY, i.e. one window at the event-record floor, on the layers with ratio 0), post (the in-layer descriptor build, host), call (the per-run attention call: upload_table + the host vector/page-row work + pack + dispatch + unpack) and fallback (the gate-open per-token interleave, 0 windows on this lane); sum_dev_ms - attn_ms is printed SIGNED as rem_ms and a value outside 0.010 ms means the six windows did not tile attn (unattributed_n then counts the ST_ATTN windows whose part byte named no window); counts_ok=0 means the observed window counts are not the ones the lane implies (prep_n = ctrl_n = comp_n = post_n = layers at L1, prep_n alone at L0a, and call_n + fallback_n = layers x seqs, i.e. exactly one of call/fallback per (layer, run)), so a silent branch change is reported instead of averaged in; ctrl_pw_us is the control per window (the P5 currency); host_comp_ms and host_call_ms are the SAME-boundary host brackets (no CUDA event), so device minus host per window is the lag delta of that interval; host_call_head_ms and host_call_tail_ms are the two HOST-ONLY halves of the call bracket (no third device mark), split at the boundary between the page-row build/four staged uploads and the FMHA launch, so head is the comp_cnt upload + the host vector work + the page-row build + the pack and tail is the launch + the unpack; host_split_n counts the call windows that recorded that boundary (call_n on the batched branch, 0 on the per-token branch) and host_call_split_rem_ms = host_call_ms - (head+tail) is SIGNED and must read 0.000000 when host_split_n == call_n, because head starts at the call's opening stamp and tail ends at its closing stamp; no new stream, no synchronisation, no D2H, no kernel, and no numeric change";

/// Whether the observed attn window counts are the ones the lane implies.
/// Pure, so the "a window count mismatch is detected, never tolerated" rule is
/// pinned by a unit test without a device.
///
/// The expectation is structural, not fitted: at L1 the layer body records
/// `prep`, `ctrl`, `comp` and `post` exactly once per layer, at L0a only `prep`;
/// and the run loop records exactly one of `call` / `fallback` per (layer, run),
/// because the two sit on opposite branches of the same `if`.
fn attn_counts_ok(l1: bool, layers: u32, seqs: u32, n: &[u32; N_ATTN_WINDOWS]) -> bool {
    if n[attn_win(ATTN_PREP)] != layers {
        return false;
    }
    if l1 {
        if n[attn_win(ATTN_CTRL)] != layers || n[attn_win(ATTN_COMP)] != layers || n[attn_win(ATTN_POST)] != layers {
            return false;
        }
    } else if n[attn_win(ATTN_CTRL)] != 0 || n[attn_win(ATTN_COMP)] != 0 || n[attn_win(ATTN_POST)] != 0 {
        return false;
    }
    let runs = layers.saturating_mul(seqs);
    n[attn_win(ATTN_CALL)].saturating_add(n[attn_win(ATTN_FALLBACK)]) == runs
}

/// The attn split's line: the six device windows of one forward, their counts,
/// the two same-boundary host brackets, and the two closure checks (the signed
/// residue and the window-count verdict). Pure (numbers in, string out), so the
/// arithmetic is pinned by a unit test without a device.
///
/// `rem_ms` = attn - sum(six). It is SIGNED on purpose: a residue above the field
/// (an attn window charged outside the six, or a mark that did not record) must
/// read negative instead of saturating to a reassuring zero.
#[allow(clippy::too_many_arguments)]
fn attn_window_text(
    w_ns: &[u64; N_ATTN_WINDOWS],
    win_n: &[u32; N_ATTN_WINDOWS],
    host_ns: &[u64; N_ATTN_WINDOWS],
    attn_ns: u64,
    marks: u32,
    refused: u32,
    unattributed: u32,
    layers: u32,
    seqs: u32,
    l1: bool,
    warm: bool,
    split_ns: &[u64; N_ATTN_HOST_SPLIT],
    split_n: u32,
) -> String {
    let sum_dev: u64 = w_ns.iter().fold(0u64, |a, v| a.saturating_add(*v));
    let brackets: u64 = host_ns.iter().fold(0u64, |a, v| a.saturating_add(*v));
    let split: u64 = split_ns.iter().fold(0u64, |a, v| a.saturating_add(*v));
    // Signed on purpose: a tail/head that does not fit inside host_call must read
    // negative, not saturate to a reassuring zero.
    let split_rem = i128::from(host_ns[attn_win(ATTN_CALL)]) - i128::from(split);
    let attn_windows: u32 = win_n.iter().fold(0u32, |a, v| a.saturating_add(*v));
    let l1_marks: u32 = win_n[attn_win(ATTN_CTRL)]
        .saturating_add(win_n[attn_win(ATTN_COMP)])
        .saturating_add(win_n[attn_win(ATTN_POST)]);
    let ms = |ns: i128| ns as f64 / 1e6;
    let rem = i128::from(attn_ns) - i128::from(sum_dev);
    let ctrl_pw_us = if win_n[attn_win(ATTN_CTRL)] == 0 {
        0.0
    } else {
        ms(i128::from(w_ns[attn_win(ATTN_CTRL)])) * 1e3 / f64::from(win_n[attn_win(ATTN_CTRL)])
    };
    let mut s = String::with_capacity(1800);
    s.push_str(&format!(
 "ds: {PREFILL_ATTN_WINDOW_LINE} forwards=1 warm={} rung={} layers={} seqs={} marks={} l1_marks={} attn_n={} refused={} unattributed_n={} counts_ok={} names={}",
        u8::from(warm),
        if l1 { "L1" } else { "L0a" },
        layers,
        seqs,
        marks,
        l1_marks,
        attn_windows,
        refused,
        unattributed,
        u8::from(attn_counts_ok(l1, layers, seqs, win_n)),
        ATTN_WINDOW_NAMES.join(",")
    ));
    for (i, v) in w_ns.iter().enumerate() {
        s.push_str(&format!(
            " {}_ms={:.6} {}_n={}",
            ATTN_WINDOW_NAMES[i],
            ms(i128::from(*v)),
            ATTN_WINDOW_NAMES[i],
            win_n[i]
        ));
    }
    s.push_str(&format!(
        " sum_dev_ms={:.6} attn_ms={:.6} rem_ms={:.6} ctrl_pw_us={:.3} host_comp_ms={:.6} \
         host_call_ms={:.6} host_call_head_ms={:.6} host_call_tail_ms={:.6} host_split_n={} \
         host_call_split_rem_ms={:.6} brackets_ms={:.6} ({PREFILL_ATTN_WINDOW_NOTE})",
        ms(i128::from(sum_dev)),
        ms(i128::from(attn_ns)),
        ms(rem),
        ctrl_pw_us,
        ms(i128::from(host_ns[attn_win(ATTN_COMP)])),
        ms(i128::from(host_ns[attn_win(ATTN_CALL)])),
        ms(i128::from(split_ns[ATTN_CALL_HEAD])),
        ms(i128::from(split_ns[ATTN_CALL_TAIL])),
        split_n,
        ms(split_rem),
        ms(i128::from(brackets))
    ));
    s
}

// ---------------------------------------------------------------------------
// The section group: host-wall brackets of the whole prefill section
// (section_enter -> setup_kv/setup_weights/setup_prompt -> forwards ->
// epilogue -> section_exit). See the module doc for the nesting rule.
// ---------------------------------------------------------------------------

/// The per-section line tag. Deliberately not a suffix of
/// [`PREFILL_STAGE_LINE`], so a lease grep for one group can never pick up the
/// other.
pub const PREFILL_SECTION_LINE: &str = "PREFLOW_SECTION";
/// The once-per-process section arming witness (proof the section marks
/// reached the driver even if the run dies before the section closes).
pub const PREFILL_SECTION_ARMED_LINE: &str = "PREFLOW_SECTION_ARMED";
/// Entry label of the R6np driver's prefill window: the `prefill_t0` stamp in
/// `ig-ep-cli`'s `run_dp_batch_n`, i.e. the exact instant the engine line's
/// `prefill_ms` is timed from. The label is printed so a reader knows which
/// engine number `section_total_ms` must equal.
pub const SECTION_ENTRY_DS_EP_CLI: &str = "ig-ep-cli:run_dp_batch_n:prefill_t0";

/// Setup span: the paged-KV pool ensure plus the per-sequence stable-slot
/// allocation, recursion-state reset and page-table detach (`phase_prologue`).
pub const SETUP_KV: usize = 0;
/// Setup span: the host weight store's slab resolution inside `dsv4_moe`
/// (host read plus staging copy or async H2D) -- the expert weights' first
/// read.
pub const SETUP_WEIGHTS: usize = 1;
/// Setup span: the driver's per-sequence prompt/token staging into the batch
/// item.
pub const SETUP_PROMPT: usize = 2;
/// Number of setup spans.
pub const N_SETUP: usize = 3;
/// Setup span names, in line order (kv, weights, prompt).
pub const SETUP_NAMES: [&str; N_SETUP] = ["kv", "weights", "prompt"];

/// Epilogue span: the output head / logits compute of one forward (the
/// `batch_head_tail` bracket, which contains the per-sequence logits D2H
/// readback on the per-sequence lane). Nested inside `epilogue_ms`.
pub const AUX_HEAD: usize = 0;
/// Epilogue span: a `ig_kernels::sync()` wait bracketed by this instrument --
/// the per-forward event-read drain in `finish_inner` plus the driver's final
/// prefill drain. Nested inside `epilogue_ms`.
pub const AUX_DRAIN: usize = 1;
/// Number of measured epilogue spans (head, drain).
pub const N_AUX: usize = 2;
/// Epilogue span names, in line order (head, drain).
pub const AUX_NAMES: [&str; N_AUX] = ["head", "drain"];

/// Tail part: the block close after the last layer -- the per-block
/// batch-upload chunk drain right after the layer loop, plus the
/// forward-boundary drain and `phase_epilogue` after the block loop. Nested
/// inside `tail_ms`; the head bracket sits between the two drains, so close and
/// head never overlap.
pub const TAIL_CLOSE: usize = 0;
/// Tail part: the driver's per-sequence logits retrieval and host argmax
/// (the merged and per-chunk `first_tok` argmax sites). Nested inside
/// `tail_ms`.
pub const TAIL_LOGITS: usize = 1;
/// Tail part: `moe_trtllm::step_end()` through the `prefill_ms` read, closed
/// immediately before `section.finish()`. Nested inside `tail_ms`.
pub const TAIL_END: usize = 2;
/// Number of measured tail parts (close, logits, end).
pub const N_TAIL_SPLIT: usize = 3;
/// Tail part names, in line order (close, logits, end).
pub const TAIL_SPLIT_NAMES: [&str; N_TAIL_SPLIT] = ["close", "logits", "end"];

/// The caliber note the section line carries.
pub const PREFILL_SECTION_NOTE: &str = "host-wall brackets of the prefill section (no CUDA event: the section spans the driver and the call boundary); gap_ms = section_total_ms - forwards_ms and seam_ms = section_total_ms - (forwards_ms + setup_prompt_ms + head_ms + tail_ms + drain_ms) are computed at print time, never stored (both saturate at 0); setup_kv/setup_weights are nested inside forwards_ms (they run inside the forward's own event chain, in its first other window) while setup_prompt and epilogue_ms are the disjoint parts of gap_ms, the rest of gap_ms being the driver seam (logits retrieval and argmax between calls, mark and print overhead); epilogue_ms = head_ms + tail_ms + drain_ms by construction, tail_ms being the residual epilogue_ms - head_ms - drain_ms (the last marked layer's phase_c, the block close, the logits retrieval seam and this instrument's own event read and print), so read head_ms (the output head's own device wait) against drain_ms (the syncs); the tail is split by three more host brackets nested inside tail_ms: close_ms (the block close after the last layer: the per-block batch-upload chunk drain plus the forward-boundary drain and phase_epilogue, excluding the head bracket), logits_ms (the driver's per-sequence logits retrieval and host argmax around the first_tok loops) and end_ms (moe_trtllm::step_end through the prefill_ms read, closed immediately before section.finish()), with tail_rest_ms computed at print time as tail_ms - close_ms - logits_ms - end_ms (saturated: the last layer's phase_c, the F5.4 tail capture, the probe's own event read and line print, the section-close bookkeeping and the unbracketed host seams), so close_ms + logits_ms + end_ms + tail_rest_ms == tail_ms by construction; seam_ms is expected under 1 percent of section_total_ms on a healthy section; prefill_ms on the engine line contains section_total_ms (the closing stamp is taken immediately after prefill_ms is read)";

fn dur_ns(d: std::time::Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// One prefill section's decomposition. All values are nanoseconds. There is
/// deliberately no gap, tail, seam or tail-rest field: each remainder is
/// computed from the parts by [`Self::gap_ns`], [`Self::tail_ns`],
/// [`Self::tail_rest_ns`] and [`Self::seam_ns`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillSectionLine {
    /// The entry label printed on the line (see [`SECTION_ENTRY_DS_EP_CLI`]).
    pub entry: &'static str,
    /// The three setup spans, in [`SETUP_NAMES`] order.
    pub setup_ns: [u64; N_SETUP],
    /// The two measured epilogue spans, in [`AUX_NAMES`] order (head, drain).
    pub aux_ns: [u64; N_AUX],
    /// The three measured tail parts, in [`TAIL_SPLIT_NAMES`] order (close,
    /// logits, end). Nested inside `tail_ns`.
    pub split_ns: [u64; N_TAIL_SPLIT],
    /// Sum of the six-mark total_ns of every forward measured inside the
    /// section.
    pub forwards_ns: u64,
    /// Per-forward post-mark tails plus the section's own close.
    pub epilogue_ns: u64,
    /// section_exit minus section_enter.
    pub section_total_ns: u64,
    /// Forwards measured inside the section (0 = no PREFLOW_STAGE line).
    pub forwards: u32,
}

impl PrefillSectionLine {
    /// Assemble the line's value. Every measured field is an input; the gap,
    /// the tail, the tail rest and the seam are not.
    #[allow(clippy::too_many_arguments)]
    pub fn account(
        entry: &'static str,
        setup_ns: [u64; N_SETUP],
        aux_ns: [u64; N_AUX],
        split_ns: [u64; N_TAIL_SPLIT],
        forwards_ns: u64,
        epilogue_ns: u64,
        section_total_ns: u64,
        forwards: u32,
    ) -> Self {
        Self {
            entry,
            setup_ns,
            aux_ns,
            split_ns,
            forwards_ns,
            epilogue_ns,
            section_total_ns,
            forwards,
        }
    }

    /// gap_ms in nanoseconds: the part of the section the six-mark lines did
    /// not cover. Computed at print time and saturated, so a forward whose
    /// event read fell back to the named-stage sum can never make it wrap.
    pub fn gap_ns(&self) -> u64 {
        self.section_total_ns.saturating_sub(self.forwards_ns)
    }

    /// Sum of the two setup spans that are nested inside forwards_ns.
    pub fn nested_setup_ns(&self) -> u64 {
        self.setup_ns[SETUP_KV].saturating_add(self.setup_ns[SETUP_WEIGHTS])
    }

    /// The output head / logits compute, summed over the section's forwards.
    pub fn head_ns(&self) -> u64 {
        self.aux_ns[AUX_HEAD]
    }

    /// The bracketed `ig_kernels::sync()` waits: one per measured forward plus
    /// the driver's final prefill drain.
    pub fn drain_ns(&self) -> u64 {
        self.aux_ns[AUX_DRAIN]
    }

    /// The epilogue's residual: per-forward post-last-mark time that is neither
    /// the head nor a drain (the final layer tail, the block close, the logits
    /// retrieval seam, the step_end hook, this instrument's event read and
    /// print). Computed at print time and saturated, never stored. It is the
    /// parent of the three tail parts below; it does not double-count them.
    pub fn tail_ns(&self) -> u64 {
        self.epilogue_ns
            .saturating_sub(self.head_ns())
            .saturating_sub(self.drain_ns())
    }

    /// The block close after the last layer, summed over the section's
    /// forwards (per-block upload chunk drain + forward-boundary drain +
    /// phase_epilogue; the head bracket is not inside it).
    pub fn close_ns(&self) -> u64 {
        self.split_ns[TAIL_CLOSE]
    }

    /// The per-sequence logits retrieval + host argmax, summed over the
    /// section's forwards.
    pub fn logits_ns(&self) -> u64 {
        self.split_ns[TAIL_LOGITS]
    }

    /// `moe_trtllm::step_end()` through the `prefill_ms` read, once per
    /// section.
    pub fn end_ns(&self) -> u64 {
        self.split_ns[TAIL_END]
    }

    /// The three measured tail parts, saturated so a synthetic out-of-range
    /// value can never make the residual below wrap.
    pub fn measured_tail_ns(&self) -> u64 {
        self.split_ns
            .iter()
            .fold(0u64, |acc, v| acc.saturating_add(*v))
    }

    /// The tail's residual: the part that is neither close, logits nor end
    /// (the last marked layer's `phase_c`, the F5.4 tail capture, this
    /// instrument's event read and line print, the section-close bookkeeping
    /// and the unbracketed host seams). Computed at print time and saturated,
    /// never stored, so close + logits + end + tail_rest == tail by
    /// construction.
    pub fn tail_rest_ns(&self) -> u64 {
        self.tail_ns().saturating_sub(self.measured_tail_ns())
    }

    /// Every part the line names as a term of the section: the staged forwards
    /// plus the prompt setup plus the three epilogue parts. The nested setup
    /// spans are deliberately absent (they are inside forwards_ns).
    pub fn accounted_ns(&self) -> u64 {
        self.forwards_ns
            .saturating_add(self.setup_ns[SETUP_PROMPT])
            .saturating_add(self.head_ns())
            .saturating_add(self.tail_ns())
            .saturating_add(self.drain_ns())
    }

    /// The driver seam that closes the identity: the section total minus the
    /// named parts. Computed at print time and saturated, so a stream-time
    /// forwards sum above the host wall can never make it wrap. Documented
    /// tolerance: under one percent of section_total on a healthy section (see
    /// [`Self::additivity_within_tolerance`]).
    pub fn seam_ns(&self) -> u64 {
        self.section_total_ns.saturating_sub(self.accounted_ns())
    }

    /// The line's own additivity check: the named parts and section_total must
    /// agree within one percent, in either direction. The positive remainder is
    /// the printed seam_ms; a part sum ABOVE section_total is the same clock
    /// mismatch on the other side (forwards_ms is a stream delta while
    /// head/tail/drain are host walls), and it is bounded by the same
    /// documented tolerance. A larger difference means a statement moved out of
    /// its bracket (the reader checks the driver, not the numbers).
    pub fn additivity_within_tolerance(&self) -> bool {
        u128::from(self.section_total_ns.abs_diff(self.accounted_ns())) * 100
            <= u128::from(self.section_total_ns)
    }

    fn ms(ns: u64) -> f64 {
        ns as f64 / 1e6
    }

    /// The one line per prefill section. The fields the first section leases
    /// read come first, byte for byte; the epilogue split is appended after the
    /// sample count and the tail split after seam_ms, so an existing grep and
    /// parser keep working.
    pub fn line(&self) -> String {
        format!(
            "ds: {PREFILL_SECTION_LINE} entry={} setup_kv_ms={:.3} setup_weights_ms={:.3} \
             setup_prompt_ms={:.3} forwards_ms={:.3} epilogue_ms={:.3} section_total_ms={:.3} \
             gap_ms={:.3} forwards={} head_ms={:.3} tail_ms={:.3} drain_ms={:.3} seam_ms={:.3} \
             close_ms={:.3} logits_ms={:.3} end_ms={:.3} tail_rest_ms={:.3} \
             ({PREFILL_SECTION_NOTE})",
            self.entry,
            Self::ms(self.setup_ns[SETUP_KV]),
            Self::ms(self.setup_ns[SETUP_WEIGHTS]),
            Self::ms(self.setup_ns[SETUP_PROMPT]),
            Self::ms(self.forwards_ns),
            Self::ms(self.epilogue_ns),
            Self::ms(self.section_total_ns),
            Self::ms(self.gap_ns()),
            self.forwards,
            Self::ms(self.head_ns()),
            Self::ms(self.tail_ns()),
            Self::ms(self.drain_ns()),
            Self::ms(self.seam_ns()),
            Self::ms(self.close_ns()),
            Self::ms(self.logits_ns()),
            Self::ms(self.end_ns()),
            Self::ms(self.tail_rest_ns()),
        )
    }
}

/// The armed section's state. Host instants only; nothing here touches the
/// device, the stream or any engine buffer.
struct Section {
    entry: &'static str,
    t0: std::time::Instant,
    setup_ns: [u64; N_SETUP],
    aux_ns: [u64; N_AUX],
    split_ns: [u64; N_TAIL_SPLIT],
    forwards_ns: u64,
    forwards: u32,
    tail_ns: u64,
    last_return: Option<std::time::Instant>,
}

thread_local! {
    static SECTION: RefCell<Option<Section>> = const { RefCell::new(None) };
}

/// Whether a section is currently open on this thread (test-visible; false
/// while disarmed by construction).
pub fn section_active() -> bool {
    if !fast_on() {
        return false;
    }
    SECTION.with(|c| c.borrow().is_some())
}

fn section_armed_line_once(entry: &'static str) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "ds: {PREFILL_SECTION_ARMED_LINE} switch={PREFILL_STAGE_SWITCH}=1 entry={entry} setup={} forwards={PREFILL_STAGE_LINE}_sum epilogue=post_mark_tail+close split={} tail_split={} host_prof={} line={PREFILL_SECTION_LINE} (the section window is opened by the driver at the same boundary its prefill_ms is timed from; gap_ms and seam_ms are computed, not stored; the tail parts are nested inside tail_ms and tail_rest is computed, not stored; the same switch arms the host probe when its own switch does not)",
            SETUP_NAMES.join(","),
            AUX_NAMES.join(","),
            TAIL_SPLIT_NAMES.join(","),
            crate::host_prof::SWITCH
        );
    });
}

/// Open the section at the driver's prefill boundary. Ok(None) keeps the path
/// byte for byte when the switch is off; a capture region is refused with the
/// named skip line (a section is a driver-level window, never a captured one).
pub fn begin_section(entry: &'static str) -> Res<Option<SectionScope>> {
    if !on()? {
        return Ok(None);
    }
    if ig_kernels::ep_capture_guard::armed() {
        skip_once("inside_capture", "where=section_begin");
        return Ok(None);
    }
    section_armed_line_once(entry);
    // A stale section from a previous error path is discarded, never merged
    // into the new one.
    SECTION.with(|c| {
        *c.borrow_mut() = Some(Section {
            entry,
            t0: std::time::Instant::now(),
            setup_ns: [0; N_SETUP],
            aux_ns: [0; N_AUX],
            split_ns: [0; N_TAIL_SPLIT],
            forwards_ns: 0,
            forwards: 0,
            tail_ns: 0,
            last_return: None,
        })
    });
    Ok(Some(SectionScope { done: false }))
}

/// The host-stamp form: Some only when the switch is armed AND a section is
/// open on this thread. The disarmed path is one cached bool load and no clock
/// read.
#[inline]
pub fn section_stamp() -> Option<std::time::Instant> {
    if !fast_on() {
        return None;
    }
    SECTION.with(|c| {
        if c.borrow().is_some() {
            Some(std::time::Instant::now())
        } else {
            None
        }
    })
}

/// Close one setup span of the open section. None (disarmed, or no section
/// open) does nothing at all.
#[inline]
pub fn section_lap(tag: usize, t0: Option<std::time::Instant>) {
    let Some(t0) = t0 else {
        return;
    };
    if tag >= N_SETUP {
        return;
    }
    let ns = dur_ns(t0.elapsed());
    SECTION.with(|c| {
        if let Some(s) = c.borrow_mut().as_mut() {
            s.setup_ns[tag] = s.setup_ns[tag].saturating_add(ns);
        }
    });
}

/// Close one measured epilogue span (head / drain) of the open section. None
/// (disarmed, or no section open) does nothing at all; an out-of-range tag
/// accumulates nothing instead of panicking a run.
#[inline]
pub fn section_lap_aux(tag: usize, t0: Option<std::time::Instant>) {
    let Some(t0) = t0 else {
        return;
    };
    if tag >= N_AUX {
        return;
    }
    let ns = dur_ns(t0.elapsed());
    SECTION.with(|c| {
        if let Some(s) = c.borrow_mut().as_mut() {
            s.aux_ns[tag] = s.aux_ns[tag].saturating_add(ns);
        }
    });
}

/// Close one measured tail part (close / logits / end) of the open section.
/// None (disarmed, or no section open) does nothing at all; an out-of-range
/// tag accumulates nothing instead of panicking a run. The three parts are
/// accumulated per site, so a section with eight forwards sums eight close and
/// eight logits spans plus one end span.
#[inline]
pub fn section_lap_tail(tag: usize, t0: Option<std::time::Instant>) {
    let Some(t0) = t0 else {
        return;
    };
    if tag >= N_TAIL_SPLIT {
        return;
    }
    let ns = dur_ns(t0.elapsed());
    SECTION.with(|c| {
        if let Some(s) = c.borrow_mut().as_mut() {
            s.split_ns[tag] = s.split_ns[tag].saturating_add(ns);
        }
    });
}

/// Fold one finished forward into the open section: its six-mark total and the
/// host span after its last mark (output head + logits readback + phase
/// epilogue). A no-op when no section is open.
fn section_note_forward(step: &PrefillStageStep, tail_ns: u64, done: std::time::Instant) {
    SECTION.with(|c| {
        if let Some(s) = c.borrow_mut().as_mut() {
            s.forwards_ns = s.forwards_ns.saturating_add(step.total_ns);
            s.forwards = s.forwards.saturating_add(1);
            s.tail_ns = s.tail_ns.saturating_add(tail_ns);
            s.last_return = Some(done);
        }
    });
}

fn cancel_section() {
    SECTION.with(|c| *c.borrow_mut() = None);
}

/// Seed an open section without reading the environment: the switch cannot be
/// armed inside the test process, so the fold and the gap are pinned by
/// starting from a known `t0` instead.
#[cfg(test)]
fn test_open_section(entry: &'static str, t0: std::time::Instant) {
    SECTION.with(|c| {
        *c.borrow_mut() = Some(Section {
            entry,
            t0,
            setup_ns: [0; N_SETUP],
            aux_ns: [0; N_AUX],
            split_ns: [0; N_TAIL_SPLIT],
            forwards_ns: 0,
            forwards: 0,
            tail_ns: 0,
            last_return: None,
        })
    });
}

fn finish_section() -> Option<PrefillSectionLine> {
    let sec = SECTION.with(|c| c.borrow_mut().take())?;
    let now = std::time::Instant::now();
    let close_ns = sec
        .last_return
        .map(|t| dur_ns(now.saturating_duration_since(t)))
        .unwrap_or(0);
    let epilogue_ns = sec.tail_ns.saturating_add(close_ns);
    let section_total_ns = dur_ns(now.saturating_duration_since(sec.t0));
    let line = PrefillSectionLine::account(
        sec.entry,
        sec.setup_ns,
        sec.aux_ns,
        sec.split_ns,
        sec.forwards_ns,
        epilogue_ns,
        section_total_ns,
        sec.forwards,
    );
    eprintln!("{}", line.line());
    Some(line)
}

/// RAII handle of one measured section: finish() stamps the exit, prints the
/// line and returns the value; dropping without it (an early return or an error
/// path) discards the section without printing, exactly like StageScope.
pub struct SectionScope {
    done: bool,
}

impl SectionScope {
    /// Stamp the exit, print the one section line and hand the value back.
    pub fn finish(mut self) -> Option<PrefillSectionLine> {
        self.done = true;
        finish_section()
    }
}

impl Drop for SectionScope {
    fn drop(&mut self) {
        if !self.done {
            cancel_section();
        }
    }
}

// ===========================================================================
// The decode group (IG_DECODE_STAGE_PROFILE, default off): event-based stage
// timing of one continuous-batch decode step.
//
// Why this group exists. The decode step reads 29.628 ms/step (IQR 0.025) on the
// BUPB lane while ep_disp_wait sits at 3.4-4.0 ms, i.e. at its measured envelope,
// so roughly 26 ms is local work whose composition is unknown: decomp.tsv splits
// the EP part only and the ranks archive is the DG lane. The prefill group above
// decomposes a prefill forward; a decode step is a different shape at different
// call sites (and its neighbours are different too), so it gets its own tags, its
// own accumulator and its own line while the event chain, the window tiling, the
// residual rule and the refusal naming stay this module's. One switch cannot
// serve both: a run that measures a prefill forward must not pay decode marks or
// print a decode line.
//
// The tags (line order) and the real boundaries of the continuous-batch block
// lane's eager body (`real/dsv4.rs` unless stated otherwise):
//
//   attn    the step's attention launches: the block's single FMHA emit
//           (paged_kv::fmha_emit_batch_grabbed, or dsv4_attention_decode on the
//           legacy lane) inside phase_a's decode-batch arm. On the
//           indexer-gate-open fallback the store/comp/attend interleave per row
//           and the whole run is charged here (see "not separable" below).
//   dense   the two projection groups: the layer's hc-pre + q/kv (+ comp/idx)
//           projections, from the layer-entry mark in batch_layer_loop to
//           phase_a's attention-section mark; and the o-projection + hc-post of
//           the attention back half, from phase_a's second dense mark to the ffn
//           front mark. The same two windows the prefill group charges to dense.
//   expert  the local expert chain: the receive-row remap plus the trtllm-gen
//           chain inside the block-level device hook, from the mark before
//           run_sel/run_in (bin/ig-ep-cli.rs, ep_layer_deepep_dev_tgt) to the
//           mark at the expert-chain end.
//   comb    the combine hand-off of that same hook: the row-out pack, the
//           (pre-issued) combine notify, the combine kernel, its completion wait
//           and the unpack into the hook's output view.
//   head    the step's output-head tail (batch_head_tail): the batched head with
//           the on-device argmax and the ids readback (IG_OUTPUT_HEAD_BATCH=1),
//           or the per-sequence head plus the logits D2H readback.
//   kv      the KV append: the block's dsv4_kv_store_decode quantization, the
//           comp/idx recursion steps and the bf16 page-row mirror, plus
//           dsv4_push_ring_block in the second kv window.
//   other   the residual: the step/block prologue, the ffn front (hc-pre + ffn
//           norm + router + shared expert), the DeepEP dispatch issue and wait
//           (ep_disp_wait), the un-rope, the layer tail (phase_c), the per-step
//           argmax and probe readbacks, and every host seam.
//
// Recording points and tiling. One event per boundary, and the window between two
// consecutive events is charged to the tag that OPENS it, so the windows tile the
// measured span with no gap and no overlap. Per layer the chain is
// dense -> other (attention section) -> kv -> attn -> kv (ring push) ->
// other (un-rope) -> dense (back half) -> other (ffn front) -> expert -> comb ->
// other (hook exit); the step adds one opening and one closing other, the head
// bracket and the layer-entry marks. A 43-layer step records about 470 events:
// host-side event traffic only (one create + one record per mark, one elapsed
// read per window), and the only added device-side call is the per-step drain.
//
// Not separable, therefore documented instead of invented:
//   * The indexer-gate-open fallback of phase_a interleaves the KV store, the
//     comp/idx recursion and the attention per row (the batch kernel has no
//     per-row visibility mask), so that run is charged to attn and kv reads 0.
//     The BUPB short cell never opens the gate (its positions stay below
//     attention.indexer.top_k), so the lease reads the batched kv lane only.
//   * The dispatch (issue + blocking wait) is not a stage of its own here: it
//     lands in other, because it already has its own instrument (IG_PROF's
//     ep_disp_wait window) and this group's question is the local part. Read
//     other_ms against the known 3.4-4.0 ms.
//   * The shared expert and the router are dense GEMMs but not projections; they
//     stay in other, like the prefill group's own rule.
//   * expert and comb exist only on the block-level device-hook lane
//     (IG_EP_DEVICE_RESIDENT + IG_EP_DEEPE_CABI). A lane without that hook runs
//     the per-sequence MoE, and the split (IG_EP_DISPATCH_SPLIT=1) and precharge
//     (IG_BATCH_DISPATCH_PRECHARGE=1) lanes run their experts in the split post
//     hook, which this group does not mark: all three read 0 and the whole MoE
//     block lands in other.
//   * The serial R=1 lane (eval_dsv4_layer) is not instrumented: its decode step
//     has no block-level boundary set and its per-token KV/attention interleave
//     has no third mark. The armed witness line names the instrumented lane so a
//     run that prints no DECODE_STAGE line cannot be mistaken for a measured one.
//
// The step window. total_ms is the first-to-last event delta of the step: from
// the driver's step entry (the `for step in 0..decode_steps` body in
// bin/ig-ep-cli.rs, before the live-row staging) to a closing stamp after the
// per-step argmax loop. Everything between those points is inside the measured
// span, including the host argmax and the per-step probe readbacks (they land in
// other). It is NOT the engine's ms_per_step: the instrument's own drain and
// window read happen after the closing stamp and add one sync per step, so an
// armed run reports a larger ms_per_step. Read the shares, not that number.
//
// Additivity and cost. The six named stages come from the recorded windows and
// other is the residual (total - named, saturated), so
// attn+dense+expert+comb+head+kv+other == total by construction and the
// per-window rounding of cudaEventElapsedTime can never break the identity. The
// aggregate is a mean per step; total_min_ms/total_max_ms carry the spread.
//
// Non-perturbation contract:
//   * default off: unset / "" / "0" arms nothing; decode_on() is one cached bool,
//     a mark is one cached bool load, and no event is created, recorded or
//     queried and no buffer is allocated;
//   * any other value is refused by name (DECODE_STAGE_PROFILE_REFUSED) at the
//     driver's step entry, before the first step, never read as "off";
//   * armed: the only device calls that did not exist are one
//     cudaEventCreateWithFlags + cudaEventRecord per mark, one
//     cudaEventElapsedTime per window and one stream sync per step (the step's
//     own ids/logits readback has already drained the stream, so the sync is
//     nearly free); no kernel, no numeric change, no launch-order change;
//   * events are created at the step's first mark and destroyed when that step's
//     recorder drops, so an armed process leaks no event.
//
// Capture guard (the lane that matters here). The decode step IS the captured
// shape: with IG_EP_CUDA_GRAPH armed (the A2.10 default-on set) the
// multi-sequence step is recorded once and replayed, so
//   * the driver's forward_dp_batch_states dispatch point refuses the run by name
//     (DECODE_STAGE_SKIP reason=graph_lane) before the graph lane is entered --
//     on the capture step and on every replay step -- and the refusal latches for
//     the rest of the process: the graph's 29.628 ms/step is NOT decomposed by
//     this instrument;
//   * any mark that still finds itself inside a capture (a nested capture, or a
//     mark reached from another lane) refuses with reason=inside_capture and
//     drops the recorder, exactly like the prefill group: a replay would re-stamp
//     capture-time events, so a number read from them would be meaningless.
// The measured run therefore needs IG_EP_CUDA_GRAPH=0 (eager body) and its
// numbers are EAGER-MODE ONLY. How to compare: in ONE lease run the same payload
// twice -- arm A without the switch (eager baseline ms_per_step and the ids gate)
// and arm B with IG_DECODE_STAGE_PROFILE=1 -- then read (1) the stage shares from
// arm B; (2) this instrument's own cost as arm B's ms_per_step minus arm A's;
// (3) the eager->graph gain from the same lease's graph arm (or from the
// performance lane's 29.628 ms/step), which the composition does not cover.
// ===========================================================================
/// The decode-group switch.
pub const DECODE_STAGE_SWITCH: &str = "IG_DECODE_STAGE_PROFILE";
/// The named refusal of an out-of-contract decode switch value.
pub const DECODE_STAGE_REFUSED: &str = "DECODE_STAGE_PROFILE_REFUSED";
/// The one aggregate line per run.
pub const DECODE_STAGE_LINE: &str = "DECODE_STAGE";
/// The once-per-process arming line.
pub const DECODE_STAGE_ARMED_LINE: &str = "DECODE_STAGE_ARMED";
/// The named skip tag (capture / graph lane / unreadable event).
pub const DECODE_STAGE_SKIP_LINE: &str = "DECODE_STAGE_SKIP";

/// The step's attention launch.
pub const D_ATTN: usize = 0;
/// The two dense projection groups.
pub const D_DENSE: usize = 1;
/// The local expert chain inside the block-level device hook.
pub const D_EXPERT: usize = 2;
/// The combine hand-off of that hook.
pub const D_COMB: usize = 3;
/// The output-head tail of the step.
pub const D_HEAD: usize = 4;
/// The KV append (store, recursion steps, mirror, ring push).
pub const D_KV: usize = 5;
/// Everything not owned by the six named stages (and the residual).
pub const D_OTHER: usize = 6;
/// Number of decode tags.
pub const N_D_TAGS: usize = 7;
/// Number of named decode stages (the line's six numeric fields before other).
pub const N_D_NAMED: usize = 6;
/// Decode tag names, indexed by the D_* constants.
pub const D_TAG_NAMES: [&str; N_D_TAGS] = ["attn", "dense", "expert", "comb", "head", "kv", "other"];

/// The caliber note the aggregate line carries, so a lease log states what the
/// numbers are instead of only how large they are.
pub const DECODE_STAGE_NOTE: &str = "event-based CUDA timestamps at the continuous-batch decode step's stage boundaries (eager body: IG_EP_CUDA_GRAPH=0); switch IG_DECODE_STAGE_PROFILE, default off; attn+dense+expert+comb+head+kv+other == total by construction, other is the residual (prologue, ffn front, layer tail, ep_disp_wait, host seams, per-step argmax); the decode graph lane is refused by name, so these numbers are eager-mode only";

/// Pure value contract of IG_DECODE_STAGE_PROFILE (unit-testable, no device).
///
/// Ok(false) = off (unset / "" / "0"), Ok(true) = armed, Err = outside the
/// contract (never clamped, never silently off).
pub fn parse_decode_switch(value: Option<&str>) -> Res<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!(
            "{DECODE_STAGE_REFUSED}: {DECODE_STAGE_SWITCH}={other} is not one of 0/1 (unset and the \
             empty string keep the decode step byte for byte; 1 arms the event-based stage timing of \
             the continuous-batch decode step; no clamping and no silent fallback)"
        )),
    }
}

/// The raw decode switch value, read once per process.
fn raw_decode() -> Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var(DECODE_STAGE_SWITCH).ok())
        .clone()
}

/// Cached latch: true only when the decode switch is armed. A typo is returned
/// as the named refusal (the driver propagates it) instead of reading as "off".
pub fn decode_on() -> Res<bool> {
    static V: OnceLock<Res<bool>> = OnceLock::new();
    V.get_or_init(|| parse_decode_switch(raw_decode().as_deref())).clone()
}

/// The hot-path form: one cached bool load.
#[inline]
fn decode_fast_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| decode_on().unwrap_or(false))
}

/// The named refusals already printed by this group (deduplicated by reason).
static DEC_SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Set by a refusal that makes every later step unmeasurable (a capture or the
/// graph lane), so the group stays quiet instead of re-arming per step.
static DECODE_REFUSED_RUN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Print one named skip line per reason (the same rule the prefill group uses: a
/// captured or unreadable step is skipped instead of printed with fabricated
/// numbers).
fn decode_skip_once(reason: &'static str, detail: &str) {
    let first = {
        let mut g = DEC_SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if g.contains(&reason) {
            false
        } else {
            g.push(reason);
            true
        }
    };
    if first {
        eprintln!(
            "ds: {DECODE_STAGE_SKIP_LINE} reason={reason} {detail} (the decode stage windows are CUDA \
             event deltas; a captured or unreadable step is skipped instead of being printed with \
             fabricated numbers)"
        );
    }
}

/// A refusal that applies to the rest of the process (the decode graph lane, a
/// capture): print it once and stop measuring.
fn decode_refuse_run(reason: &'static str, detail: &str) {
    decode_skip_once(reason, detail);
    DECODE_REFUSED_RUN.store(true, Ordering::Relaxed);
}

/// Number of decode events actually recorded (test-visible; 0 while disarmed).
static DECODE_RECORDED: AtomicU64 = AtomicU64::new(0);

/// Decode events recorded since process start. Only an armed step moves this.
pub fn decode_recorded_marks() -> u64 {
    DECODE_RECORDED.load(Ordering::Relaxed)
}

/// One decode step's recorder: the event chain, the tag that opens each window
/// and the host-side counters. Dropping it destroys every event it owns.
struct DecRecorder {
    ev: Vec<ig_kernels::XTimeEvent>,
    tags: Vec<u8>,
    n_seq: u32,
    layers: u32,
    bad: u32,
}

thread_local! {
    static DEC_REC: RefCell<Option<DecRecorder>> = const { RefCell::new(None) };
}

/// Whether a decode-step recorder is installed on this thread (test-visible;
/// false while disarmed by construction).
pub fn decode_active() -> bool {
    DEC_REC.with(|c| c.borrow().is_some())
}

fn decode_take() -> Option<DecRecorder> {
    DEC_REC.with(|c| c.borrow_mut().take())
}

fn decode_cancel() {
    let _ = decode_take();
}

/// Create and record one event on the step's stream. The Err is the device
/// refusal (the caller counts it in bad, or skips the step at its opening mark).
fn decode_record_event() -> std::result::Result<ig_kernels::XTimeEvent, ()> {
    let e = ig_kernels::XTimeEvent::new().map_err(|_| ())?;
    e.record().map_err(|_| ())?;
    DECODE_RECORDED.fetch_add(1, Ordering::Relaxed);
    Ok(e)
}

fn decode_install(n_seq: usize) -> bool {
    let mut rec = DecRecorder {
        ev: Vec::new(),
        tags: Vec::new(),
        n_seq: n_seq as u32,
        layers: 0,
        bad: 0,
    };
    // The step's opening stamp: the driver's per-step staging and the engine
    // prologue through the first layer entry are charged to other.
    match decode_record_event() {
        Ok(e) => {
            rec.tags.push(D_OTHER as u8);
            rec.ev.push(e);
        }
        Err(()) => {
            decode_skip_once("event_create", "where=step_start");
            return false;
        }
    }
    DEC_REC.with(|c| *c.borrow_mut() = Some(rec));
    true
}

/// Record one boundary of the current decode step. No-op unless the switch is
/// armed and a recorder is installed; a capture is refused with the named skip
/// line and the recorder is dropped.
#[inline]
pub fn decode_mark(tag: usize) {
    if !decode_fast_on() || tag >= N_D_TAGS {
        return;
    }
    decode_mark_body(tag);
}

fn decode_mark_body(tag: usize) {
    // A refused run (the captured decode graph, or a capture) has already
    // dropped the recorder; return without touching the guard, the thread-local
    // or the device, so the refusal also keeps a capture free of this group.
    if DECODE_REFUSED_RUN.load(Ordering::Relaxed) {
        return;
    }
    if ig_kernels::ep_capture_guard::armed() {
        decode_refuse_run("inside_capture", "where=decode_mark");
        decode_cancel();
        return;
    }
    DEC_REC.with(|cell| {
        let mut slot = cell.borrow_mut();
        let Some(rec) = slot.as_mut() else {
            return;
        };
        match decode_record_event() {
            Ok(e) => {
                rec.tags.push(tag as u8);
                rec.ev.push(e);
            }
            Err(()) => rec.bad += 1,
        }
    });
}

/// Count one layer of the current decode step (the line's layers_per_step).
#[inline]
pub fn decode_note_layer() {
    if !decode_fast_on() {
        return;
    }
    DEC_REC.with(|cell| {
        if let Some(rec) = cell.borrow_mut().as_mut() {
            rec.layers += 1;
        }
    });
}

/// Refuse the whole run by name when the step is about to take a lane this group
/// cannot measure (the captured whole-step decode graph). Called at the engine's
/// dispatch point, before the graph lane is entered, so both the capture step and
/// every replay step are covered; the refusal latches.
pub fn decode_refuse_lane(reason: &'static str, detail: &str) {
    if !decode_fast_on() {
        return;
    }
    decode_refuse_run(reason, detail);
    decode_cancel();
}

fn decode_armed_line_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        eprintln!(
            "ds: {DECODE_STAGE_ARMED_LINE} switch={DECODE_STAGE_SWITCH}=1 stages={} \
             event_based=1 lane=continuous_batch_block_decode(eager) (one {DECODE_STAGE_LINE} line per \
             run, mean per step; default off: unset/0 creates no event, records nothing and allocates \
             nothing; the captured decode graph is refused by name, so a measured run needs \
             IG_EP_CUDA_GRAPH=0 and the numbers are eager-mode only; the serial R=1 decode loop is not \
             instrumented)",
            D_TAG_NAMES.join(",")
        );
    });
}
/// One decode step's decomposition. All values are nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeStageStep {
    /// Sequences (rows) in the step (n).
    pub n_seq: u32,
    /// The six named stage sums, in D_TAG_NAMES order (attn..kv).
    pub stage_ns: [u64; N_D_NAMED],
    /// The residual (see the group doc).
    pub other_ns: u64,
    /// First-to-last event delta of the step.
    pub total_ns: u64,
    /// Layer entries seen.
    pub layers: u32,
    /// Events recorded (one per mark, plus the opening and closing stamps).
    pub marks: u32,
    /// Windows whose elapsed read failed (0 = a valid reading).
    pub bad: u32,
}

impl DecodeStageStep {
    /// Pure accounting shared by the reader and the tests: the six named stages
    /// come from the recorded windows and other is the residual, so the six
    /// named fields plus other always add up to total_ns. The other windows
    /// themselves are deliberately not summed: they exist to CLOSE the preceding
    /// stage window at the right boundary, and the residual is the only
    /// definition that stays additive under per-window rounding.
    pub fn account(
        n_seq: u32,
        stage_ns: [u64; N_D_NAMED],
        total_ns: u64,
        layers: u32,
        marks: u32,
        bad: u32,
    ) -> Self {
        let named: u64 = stage_ns.iter().sum();
        Self {
            n_seq,
            stage_ns,
            other_ns: total_ns.saturating_sub(named),
            total_ns,
            layers,
            marks,
            bad,
        }
    }

    /// Sum of the six named stages.
    pub fn named_ns(&self) -> u64 {
        self.stage_ns.iter().sum()
    }

    fn ms(ns: u64) -> f64 {
        ns as f64 / 1e6
    }

    /// One step's line, in the switch's documented field order. The run prints
    /// the aggregate ([`DecodeStageAcc::summary_line`]), not this; it
    /// exists for the field order and the accounting to be pinned by a test.
    pub fn line(&self) -> String {
        format!(
            "ds: {DECODE_STAGE_LINE} step n={} attn_ms={:.3} dense_ms={:.3} expert_ms={:.3} \
             comb_ms={:.3} head_ms={:.3} kv_ms={:.3} other_ms={:.3} total_ms={:.3} layers={} \
             marks={} bad={} ({DECODE_STAGE_NOTE})",
            self.n_seq,
            Self::ms(self.stage_ns[D_ATTN]),
            Self::ms(self.stage_ns[D_DENSE]),
            Self::ms(self.stage_ns[D_EXPERT]),
            Self::ms(self.stage_ns[D_COMB]),
            Self::ms(self.stage_ns[D_HEAD]),
            Self::ms(self.stage_ns[D_KV]),
            Self::ms(self.other_ns),
            Self::ms(self.total_ns),
            self.layers,
            self.marks,
            self.bad,
        )
    }
}

/// Run-level accumulator (pure host; the values are already-taken step sums).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeStageAcc {
    pub steps: u64,
    pub stage_ns: [u64; N_D_NAMED],
    pub other_ns: u64,
    pub total_ns: u64,
    pub layers: u64,
    pub marks: u64,
    pub bad: u64,
    pub n_min: u32,
    pub n_max: u32,
    /// Fastest and slowest step of the run (the spread the mean hides).
    pub total_min_ns: u64,
    pub total_max_ns: u64,
}

impl DecodeStageAcc {
    /// Fold one step in.
    pub fn add(&mut self, step: &DecodeStageStep) {
        if self.steps == 0 {
            self.n_min = step.n_seq;
            self.n_max = step.n_seq;
            self.total_min_ns = step.total_ns;
            self.total_max_ns = step.total_ns;
        }
        self.n_min = self.n_min.min(step.n_seq);
        self.n_max = self.n_max.max(step.n_seq);
        self.total_min_ns = self.total_min_ns.min(step.total_ns);
        self.total_max_ns = self.total_max_ns.max(step.total_ns);
        self.steps += 1;
        for (dst, v) in self.stage_ns.iter_mut().zip(step.stage_ns.iter()) {
            *dst = dst.saturating_add(*v);
        }
        self.other_ns = self.other_ns.saturating_add(step.other_ns);
        self.total_ns = self.total_ns.saturating_add(step.total_ns);
        self.layers = self.layers.saturating_add(step.layers as u64);
        self.marks = self.marks.saturating_add(step.marks as u64);
        self.bad = self.bad.saturating_add(step.bad as u64);
    }

    /// Mean per step, in milliseconds, in line order (attn..kv, other, total).
    pub fn mean_ms(&self) -> [f64; N_D_NAMED + 2] {
        let d = self.steps.max(1) as f64;
        let mut out = [0.0f64; N_D_NAMED + 2];
        for (o, v) in out.iter_mut().zip(self.stage_ns.iter()) {
            *o = *v as f64 / 1e6 / d;
        }
        out[N_D_NAMED] = self.other_ns as f64 / 1e6 / d;
        out[N_D_NAMED + 1] = self.total_ns as f64 / 1e6 / d;
        out
    }

    /// The one aggregate line per run (mean per decode step).
    pub fn summary_line(&self) -> String {
        let m = self.mean_ms();
        let d = self.steps.max(1) as f64;
        format!(
            "ds: {DECODE_STAGE_LINE} steps={} n_min={} n_max={} attn_ms={:.3} dense_ms={:.3} \
             expert_ms={:.3} comb_ms={:.3} head_ms={:.3} kv_ms={:.3} other_ms={:.3} total_ms={:.3} \
             layers_per_step={:.2} marks_per_step={:.1} bad={} total_min_ms={:.3} total_max_ms={:.3} \
             ({DECODE_STAGE_NOTE})",
            self.steps,
            self.n_min,
            self.n_max,
            m[D_ATTN],
            m[D_DENSE],
            m[D_EXPERT],
            m[D_COMB],
            m[D_HEAD],
            m[D_KV],
            m[N_D_NAMED],
            m[N_D_NAMED + 1],
            self.layers as f64 / d,
            self.marks as f64 / d,
            self.bad,
            DecodeStageStep::ms(self.total_min_ns),
            DecodeStageStep::ms(self.total_max_ns),
        )
    }
}

/// Process-global decode run accumulator (one rank per process; the flush happens
/// on the host between steps).
static DEC_RUN: Mutex<DecodeStageAcc> = Mutex::new(DecodeStageAcc {
    steps: 0,
    stage_ns: [0; N_D_NAMED],
    other_ns: 0,
    total_ns: 0,
    layers: 0,
    marks: 0,
    bad: 0,
    n_min: 0,
    n_max: 0,
    total_min_ns: 0,
    total_max_ns: 0,
});

fn decode_acc_add(step: &DecodeStageStep) {
    let mut g = DEC_RUN.lock().unwrap_or_else(|e| e.into_inner());
    g.add(step);
}

/// Print the run aggregate once (no-op when no step was measured) and reset the
/// accumulator. Called by the driver after its decode loop.
pub fn decode_flush_summary() {
    if !decode_fast_on() {
        return;
    }
    // A half-open step (an error path that dropped its guard) never reaches the
    // aggregate: its windows were not read.
    decode_cancel();
    let acc = {
        let mut g = DEC_RUN.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *g)
    };
    if acc.steps == 0 {
        return;
    }
    eprintln!("{}", acc.summary_line());
}

fn decode_finish_inner() -> Option<DecodeStageStep> {
    let mut rec = decode_take()?;
    // The step's closing stamp: the per-step argmax, the probe readbacks and the
    // driver's bookkeeping are charged to the window this closes.
    match decode_record_event() {
        Ok(e) => {
            rec.tags.push(D_OTHER as u8);
            rec.ev.push(e);
        }
        Err(()) => rec.bad += 1,
    }
    if rec.ev.len() < 2 {
        return None;
    }
    // One drain per step: elapsed() must never read a pending event. The step's
    // own ids/logits readback has already drained the stream, so this is nearly
    // free, and it sits AFTER the closing stamp (it is not part of any window).
    let _ = ig_kernels::sync();
    let mut win = [0u64; N_D_TAGS];
    let mut bad = rec.bad;
    for i in 0..rec.ev.len() - 1 {
        match rec.ev[i + 1].elapsed(&rec.ev[i]) {
            Ok(us) => {
                let t = rec.tags[i] as usize;
                win[t] = win[t].saturating_add(us_to_ns(us));
            }
            Err(_) => bad += 1,
        }
    }
    let last = rec.ev.len() - 1;
    let total = match rec.ev[last].elapsed(&rec.ev[0]) {
        Ok(us) => us_to_ns(us),
        Err(_) => win.iter().sum(),
    };
    let named = [win[D_ATTN], win[D_DENSE], win[D_EXPERT], win[D_COMB], win[D_HEAD], win[D_KV]];
    let step =
        DecodeStageStep::account(rec.n_seq, named, total, rec.layers, rec.ev.len() as u32, bad);
    if bad > 0 {
        decode_skip_once(
            "event_read",
            &format!(
                "windows={} bad={bad} total_ms={:.3}",
                rec.ev.len().saturating_sub(1),
                DecodeStageStep::ms(step.total_ns)
            ),
        );
    }
    decode_acc_add(&step);
    // The recorder (and with it every event it owns) is dropped here.
    Some(step)
}

/// RAII handle of one measured decode step: finish() reads the windows and folds
/// the step into the run accumulator; dropping without it (an early return or an
/// error path) discards the recorder.
pub struct DecodeStepScope {
    done: bool,
}

impl DecodeStepScope {
    /// Close the step: record the closing stamp, drain, read the windows and fold
    /// the step in. The one line is printed by the run flush.
    pub fn finish(mut self) {
        self.done = true;
        let _ = decode_finish_inner();
    }
}

impl Drop for DecodeStepScope {
    fn drop(&mut self) {
        if !self.done {
            decode_cancel();
        }
    }
}

fn decode_begin_checked(seqs: usize) -> Res<Option<DecodeStepScope>> {
    if DECODE_REFUSED_RUN.load(Ordering::Relaxed) {
        return Ok(None);
    }
    if ig_kernels::ep_capture_guard::armed() {
        decode_refuse_run("inside_capture", "where=begin_step");
        decode_cancel();
        return Ok(None);
    }
    decode_armed_line_once();
    // A stale recorder from a previous step (an error path that dropped its guard
    // without finishing) is discarded here before the new chain starts.
    decode_cancel();
    if !decode_install(seqs) {
        return Ok(None);
    }
    Ok(Some(DecodeStepScope { done: false }))
}

/// Open one measured decode step when the switch is armed. Ok(None) keeps the
/// step byte for byte when the switch is off, when a capture (or the captured
/// decode graph) already refused the run, or when the first event cannot be
/// created.
pub fn decode_begin_step(seqs: usize) -> Res<Option<DecodeStepScope>> {
    if !decode_on()? {
        return Ok(None);
    }
    decode_begin_checked(seqs)
}

/// The refusals already printed (test-visible; deduplicated by reason).
#[cfg(test)]
fn decode_skip_reasons() -> Vec<&'static str> {
    DEC_SEEN.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The begin path without the environment latch: the switch cannot be armed
/// inside the test process, so the capture check is pinned by starting here.
#[cfg(test)]
fn decode_begin_step_test(seqs: usize) -> Res<Option<DecodeStepScope>> {
    decode_begin_checked(seqs)
}

/// The mark path without the environment latch (same reason).
#[cfg(test)]
fn decode_mark_test(tag: usize) {
    decode_mark_body(tag);
}

/// The lane refusal without the environment latch (same reason).
#[cfg(test)]
fn decode_refuse_lane_test(reason: &'static str, detail: &str) {
    decode_refuse_run(reason, detail);
    decode_cancel();
}



#[cfg(test)]
mod tests {
    use super::*;

    /// Measurement hygiene: the warm role belongs to exactly ONE forward. The
    /// stage switch cannot be armed inside the test process, so the latch is
    /// driven directly -- the property under test is the consumption, not the
    /// arming: a role that survived its forward would silently exclude the NEXT
    /// (measured) forward from PREFLOW_STAGE_SUMMARY.
    #[test]
    fn the_warm_role_is_consumed_once_and_never_leaks() {
        warm_disarm();
        assert!(!take_warm_role(), "no role by default");
        WARM_PENDING.store(true, Ordering::SeqCst);
        assert!(take_warm_role(), "the armed role is seen once");
        assert!(!take_warm_role(), "and never a second time");
    }

    /// Disarming is idempotent and beats a pending role (the driver's belt for an
    /// error return between the two passes).
    #[test]
    fn disarm_drops_a_pending_warm_role() {
        WARM_PENDING.store(true, Ordering::SeqCst);
        warm_disarm();
        assert!(!take_warm_role());
    }

    #[test]
    fn the_switch_is_off_by_default_and_refuses_everything_else() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert!(!parse_switch(off).unwrap(), "{off:?} must be off");
        }
        for on in [Some("1"), Some(" 1 ")] {
            assert!(parse_switch(on).unwrap(), "{on:?} must be armed");
        }
        for bad in ["2", "true", "on", "yes", "1.0", "-1", "01"] {
            let e = parse_switch(Some(bad)).expect_err(bad);
            assert!(
                e.starts_with(PREFILL_STAGE_REFUSED),
                "{bad}: the refusal must be named, got {e}"
            );
            assert!(
                e.contains(PREFILL_STAGE_SWITCH),
                "{bad}: missing the switch name: {e}"
            );
        }
    }

    #[test]
    fn the_shape_classifier_agrees_with_the_witness_phase() {
        // The two modules name the same four shapes; one must not drift.
        let cases: [&[u32]; 6] = [&[], &[1, 1, 1, 1, 1, 1, 1, 1], &[2, 1], &[128; 8], &[2], &[1]];
        for ntok in cases {
            let (shape, n) = classify(ntok.iter().map(|&v| v as usize));
            let want = crate::real::prefill_witness::phase_of(ntok);
            let got = match shape {
                Shape::Empty => "empty",
                Shape::Decode => "decode",
                Shape::Prefill => "prefill",
                Shape::Mixed => "mixed",
            };
            assert_eq!(got, want, "{ntok:?}");
            assert_eq!(n, ntok.len());
        }
    }

    #[test]
    fn the_line_names_every_field_in_order_and_adds_up() {
        // plan/expert/attn/dense/kv = 1..5 ms, total 21 ms, so other = 6 ms.
        let step = PrefillStageStep::account(
            8,
            [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
            21_000_000,
            43,
            486,
            0,
        );
        assert_eq!(step.named_ns(), 15_000_000);
        assert_eq!(step.other_ns, 6_000_000);
        assert_eq!(
            step.named_ns() + step.other_ns,
            step.total_ns,
            "the six fields must add up to total"
        );
        let line = step.line();
        assert!(
            line.starts_with(
                "ds: PREFLOW_STAGE n=8 plan_ms=1.000 expert_ms=2.000 attn_ms=3.000 \
                 dense_ms=4.000 kv_ms=5.000 other_ms=6.000 total_ms=21.000 layers=43 marks=486 \
                 bad=0 "
            ),
            "{line}"
        );
        assert!(line.contains("event-based"), "{line}");
        assert!(line.contains("default off"), "{line}");
    }

    #[test]
    fn other_is_the_residual_and_saturates_never_negatively() {
        // A sum of windows above the span (per-window rounding) must not make
        // other wrap: it saturates at zero and the identity still holds against
        // the rounded total.
        let step = PrefillStageStep::account(1, [10, 10, 10, 10, 10], 49, 1, 6, 0);
        assert_eq!(step.other_ns, 0);
        assert_eq!(step.named_ns() + step.other_ns, 50);
        // The empty case prints zeros, not a division error.
        let empty = PrefillStageStep::default();
        assert_eq!(empty.total_ns, 0);
        assert!(empty.line().contains("total_ms=0.000"));
    }

    #[test]
    fn the_run_accumulator_is_a_mean_per_forward_and_counts_the_window() {
        let mut acc = PrefillStageAcc::default();
        assert_eq!(acc.forwards, 0);
        assert_eq!(acc.mean_ms(), [0.0; N_NAMED + 2]);
        // Two forwards, 1..5 ms named and 6 ms residual, 21 ms total each.
        for n in [8u32, 1u32] {
            acc.add(&PrefillStageStep::account(
                n,
                [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
                21_000_000,
                43,
                486,
                0,
            ));
        }
        assert_eq!(acc.forwards, 2);
        assert_eq!(acc.n_min, 1);
        assert_eq!(acc.n_max, 8);
        assert_eq!(acc.layers, 86);
        assert_eq!(acc.marks, 972);
        let m = acc.mean_ms();
        assert_eq!(m, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 21.0]);
        let line = acc.summary_line();
        assert!(
            line.starts_with(
                "ds: PREFLOW_STAGE_SUMMARY forwards=2 n_min=1 n_max=8 plan_ms=1.000 \
                 expert_ms=2.000 attn_ms=3.000 dense_ms=4.000 kv_ms=5.000 other_ms=6.000 \
                 total_ms=21.000 layers_per_forward=43.00 marks_per_forward=486.0 bad=0"
            ),
            "{line}"
        );
        // A flush with nothing measured prints nothing and resets nothing.
        flush_summary();
        assert_eq!(acc.forwards, 2);
    }

    #[test]
    fn the_other_split_tags_are_appended_after_other_and_named_in_line_order() {
        // The pre-split tag set was six (plan..other); the split may only APPEND
        // after it, or the five named stages an existing parser reads shift.
        // The other-rest split appends after the other split for the same
        // reason, and the kv slices are not tags at all (they ride on kv).
        let appended = [ST_FFN, ST_EP, ST_LTAIL];
        assert_eq!(N_TAGS, 6 + N_PARTS + N_REST_PARTS);
        assert_eq!(appended, [6, 7, 8]);
        assert_eq!(&TAG_NAMES[6..6 + N_PARTS], &PART_NAMES);
        assert_eq!([ST_SEAM, ST_UNROPE, ST_PF], [9, 10, 11]);
        assert_eq!(&TAG_NAMES[6 + N_PARTS..], &REST_PART_NAMES);
        assert_eq!(REST_PART_NAMES, ["seam", "unrope", "prologue_final"]);
        assert_eq!(PART_NAMES, ["ffn", "ep", "ltail"]);
        // The three parts are not named stages: the line's five numeric fields
        // before other stay the same five, and every appended tag follows both
        // other and the named block (a runtime fold, so the check is not a
        // constant clippy can fold away).
        assert_eq!(N_NAMED, 5);
        assert_eq!(ST_OTHER, 5, "other stays the last pre-split tag");
        assert!(
            appended.iter().all(|t| *t > ST_OTHER),
            "the split must follow other, i.e. after every named stage"
        );
    }

    #[test]
    fn the_other_split_names_the_parts_in_order_and_adds_up() {
        // plan..kv = 1..5 ms, total 21 ms, so other = 6 ms. The split's three
        // parts are nested inside that 6 ms: 2 + 3 + 1, leaving no residual.
        let step = PrefillStageStep::account(
            8,
            [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
            21_000_000,
            43,
            486,
            0,
        )
        .with_parts([2_000_000, 3_000_000, 1_000_000]);
        assert_eq!(step.other_ns, 6_000_000, "other keeps its pre-split reading");
        assert_eq!(step.named_ns() + step.other_ns, step.total_ns);
        assert_eq!(step.parts_sum_ns(), 6_000_000);
        assert_eq!(step.other_rest_ns(), 0);
        assert!(step.other_closes(), "ffn + ep + ltail + rest == other");
        let line = step.line();
        assert!(
            line.starts_with(
                "ds: PREFLOW_STAGE n=8 plan_ms=1.000 expert_ms=2.000 attn_ms=3.000 \
                 dense_ms=4.000 kv_ms=5.000 other_ms=6.000 total_ms=21.000 layers=43 marks=486 \
                 bad=0 ffn_ms=2.000 ep_ms=3.000 ltail_ms=1.000 other_rest_ms=0.000 "
            ),
            "{line}"
        );
        // Order inside the appended block, so a parser can read it positionally.
        let pos = |k: &str| line.find(k).unwrap_or_else(|| panic!("{k} missing: {line}"));
        assert!(pos("ffn_ms=") < pos("ep_ms="));
        assert!(pos("ep_ms=") < pos("ltail_ms="));
        assert!(pos("ltail_ms=") < pos("other_rest_ms="));
        // A partial split leaves the remainder in other_rest instead of
        // re-labelling it.
        let partial = PrefillStageStep::account(
            8,
            [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
            21_000_000,
            43,
            486,
            0,
        )
        .with_parts([1_000_000, 1_000_000, 1_000_000]);
        assert_eq!(partial.parts_sum_ns(), 3_000_000);
        assert_eq!(partial.other_rest_ns(), 3_000_000);
        assert!(partial.other_closes());
    }

    #[test]
    fn the_other_split_leaves_the_named_stages_and_other_byte_identical() {
        // The split re-tags windows that were already charged to other, so the
        // five named stages, other and total must be the SAME values with and
        // without parts, and the line up to `bad=` must be byte-identical.
        let named = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000];
        let plain = PrefillStageStep::account(8, named, 21_000_000, 43, 486, 0);
        let split = plain.with_parts([2_000_000, 3_000_000, 1_000_000]);
        assert_eq!(split.stage_ns, plain.stage_ns);
        assert_eq!(split.other_ns, plain.other_ns);
        assert_eq!(split.total_ns, plain.total_ns);
        assert_eq!(split.named_ns(), plain.named_ns());
        let prefix = |s: &str| s.split("bad=").next().unwrap_or_default().to_string();
        assert_eq!(prefix(&split.line()), prefix(&plain.line()));
        assert!(split.line().contains("bad=0 ffn_ms="), "{}", split.line());
        // A step that never saw the split marks (another lane, a unit test)
        // keeps zeros and a residual equal to other: the field is still there,
        // so the shape of the line is lane-independent.
        assert_eq!(plain.parts_ns, [0; N_PARTS]);
        assert_eq!(plain.other_rest_ns(), plain.other_ns);
        assert!(plain.other_closes());
    }

    #[test]
    fn the_other_split_saturates_and_the_closure_check_is_not_vacuous() {
        // Parts above the residual can only come from an instrument bug (a
        // re-tag that landed on a NAMED window): the residual saturates at zero
        // and the closure check reports the inconsistency instead of hiding it.
        let step = PrefillStageStep::account(1, [0; N_NAMED], 10, 1, 3, 0).with_parts([20, 20, 20]);
        assert_eq!(step.other_ns, 10);
        assert_eq!(step.parts_sum_ns(), 60);
        assert_eq!(step.other_rest_ns(), 0);
        assert!(
            !step.other_closes(),
            "parts above other must fail the closure, not pass silently"
        );
        // The line still prints (a bad reading is visible, never a panic).
        assert!(step.line().contains("other_rest_ms=0.000"));
    }

    #[test]
    fn the_other_split_averages_the_parts_with_the_named_stages() {
        let mut acc = PrefillStageAcc::default();
        assert_eq!(acc.parts_mean_ms(), [0.0; N_PARTS + 1]);
        for _ in 0..2 {
            acc.add(
                &PrefillStageStep::account(
                    8,
                    [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
                    21_000_000,
                    43,
                    486,
                    0,
                )
                .with_parts([2_000_000, 3_000_000, 1_000_000]),
            );
        }
        assert_eq!(acc.parts_ns, [4_000_000, 6_000_000, 2_000_000]);
        assert_eq!(acc.parts_mean_ms(), [2.0, 3.0, 1.0, 0.0]);
        let line = acc.summary_line();
        // The summary's pre-split prefix is unchanged; the parts are appended
        // after `bad=`, exactly like the per-forward line.
        assert!(
            line.starts_with(
                "ds: PREFLOW_STAGE_SUMMARY forwards=2 n_min=8 n_max=8 plan_ms=1.000 \
                 expert_ms=2.000 attn_ms=3.000 dense_ms=4.000 kv_ms=5.000 other_ms=6.000 \
                 total_ms=21.000 layers_per_forward=43.00 marks_per_forward=486.0 bad=0 \
                 ffn_ms=2.000 ep_ms=3.000 ltail_ms=1.000 other_rest_ms=0.000 "
            ),
            "{line}"
        );
    }

    #[test]
    fn the_pf_split_is_a_second_classification_and_adds_up() {
        // prologue_final is 3.5 ms of a 21 ms forward whose other reads 6 ms.
        // The three slices are windows of the SAME field, so prologue_final,
        // other_rest, other, the named stages and total must not move and the
        // computed remainder is zero.
        let named = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000];
        let plain = PrefillStageStep::account(8, named, 21_000_000, 43, 486, 0)
            .with_rest_parts([500_000, 300_000, 3_500_000]);
        let split = plain.with_pf_parts([1_200_000, 800_000, 1_500_000]);
        assert_eq!(
            split.rest_parts_ns, plain.rest_parts_ns,
            "the PF split is not a re-tag: the rest parts keep their windows"
        );
        assert_eq!(split.pf_ns(), 3_500_000);
        assert_eq!(split.stage_ns, plain.stage_ns, "no named stage may move");
        assert_eq!(split.other_ns, plain.other_ns);
        assert_eq!(split.other_rest_ns(), plain.other_rest_ns());
        assert_eq!(split.total_ns, plain.total_ns);
        assert_eq!(split.pf_parts_sum_ns(), 3_500_000);
        assert_eq!(split.pf_rem_ns(), 0);
        assert!(split.pf_closes(), "prologue + setup_kv + final + rem == prologue_final");
        assert!(split.rest_closes(), "the other-rest identity is untouched");
        assert!(split.other_closes());
        // Field order on the line: the PF block is appended after kv_rest_ms
        // (append-only) and inside it the slices come in PF_PART_NAMES order
        // followed by the computed residual and then the two companions.
        assert_eq!(PF_PART_NAMES, ["prologue", "setup_kv", "final"]);
        assert_eq!(SL_NAMES, ["setup_w", "first_dense"]);
        let line = split.line();
        assert!(
            line.contains(
                "ring_push_ms=0.000 kv_rest_ms=5.000 pf_prologue_ms=1.200 \
                 pf_setup_kv_ms=0.800 pf_final_ms=1.500 pf_rem_ms=0.000 \
                 pf_setup_w_ms=0.000 pf_first_dense_ms=0.000 "
            ),
            "{line}"
        );
        let pos = |k: &str| line.find(k).unwrap_or_else(|| panic!("{k} missing: {line}"));
        for pair in [
            ("kv_rest_ms=", "pf_prologue_ms="),
            ("pf_prologue_ms=", "pf_setup_kv_ms="),
            ("pf_setup_kv_ms=", "pf_final_ms="),
            ("pf_final_ms=", "pf_rem_ms="),
            ("pf_rem_ms=", "pf_setup_w_ms="),
            ("pf_setup_w_ms=", "pf_first_dense_ms="),
        ] {
            assert!(pos(pair.0) < pos(pair.1), "{} must precede {}: {line}", pair.0, pair.1);
        }
        // A step that never saw a PF slice (another lane, a unit test) keeps
        // zeros, and then the remainder is the whole field: the shape is
        // lane-independent, exactly like the kv residual.
        assert_eq!(plain.pf_parts_ns, [0; N_PF_PARTS]);
        assert_eq!(plain.pf_rem_ns(), plain.pf_ns());
        assert!(plain.pf_closes());
        // A partially sliced field leaves the rest in the remainder instead of
        // re-labelling it.
        let partial = plain.with_pf_parts([1_000_000, 0, 0]);
        assert_eq!(partial.pf_parts_sum_ns(), 1_000_000);
        assert_eq!(partial.pf_rem_ns(), 2_500_000);
        assert!(partial.pf_closes());
    }

    #[test]
    fn the_pf_split_saturates_and_the_closure_check_is_not_vacuous() {
        // prologue_final = 50 us, slices 40+40+40: a slice counted twice (the one
        // defect this split can have, a slice mark on a window prologue_final
        // does not own) makes the sum exceed the field. The residual saturates at
        // zero and the closure check reports it instead of hiding it; the line
        // still prints.
        let step = PrefillStageStep::account(1, [0, 0, 0, 0, 100], 100, 1, 4, 0)
            .with_rest_parts([0, 0, 50])
            .with_pf_parts([40, 40, 40]);
        assert_eq!(step.pf_ns(), 50);
        assert_eq!(step.pf_parts_sum_ns(), 120);
        assert_eq!(step.pf_rem_ns(), 0);
        assert!(!step.pf_closes(), "slices above prologue_final must fail");
        assert!(step.line().contains("pf_rem_ms=0.000"), "{}", step.line());
        // The documented tolerance is 1 percent of the field: 0.5 percent of
        // re-rounding closes, 5 percent does not.
        let base = PrefillStageStep::account(1, [0, 0, 0, 0, 0], 0, 1, 4, 0)
            .with_rest_parts([0, 0, 100_000_000]);
        assert_eq!(base.pf_tolerance_ns(), 1_000_000);
        let rounded = base.with_pf_parts([40_000_000, 30_000_000, 30_500_000]);
        assert_eq!(rounded.pf_rem_ns(), 0);
        assert!(rounded.pf_closes(), "{}", rounded.line());
        let drifted = base.with_pf_parts([40_000_000, 40_000_000, 25_000_000]);
        assert!(!drifted.pf_closes(), "{}", drifted.line());
    }

    #[test]
    fn the_pf_companions_are_read_against_the_windows_they_slice() {
        // setup_w and first_dense keep their primary tag, so they are NOT parts
        // of prologue_final: they must leave the PF identity, the named stages
        // and every other field untouched, and the only invariant they owe is
        // that they fit inside the window they slice.
        let named = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000];
        let step = PrefillStageStep::account(8, named, 21_000_000, 43, 486, 0)
            .with_parts([2_000_000, 1_000_000, 1_000_000])
            .with_rest_parts([500_000, 300_000, 3_500_000])
            .with_pf_parts([1_200_000, 800_000, 1_500_000]);
        let sliced = step.with_slices([3_000_000, 4_000_000]);
        assert_eq!(sliced.pf_parts_ns, step.pf_parts_ns, "companions are not PF parts");
        assert_eq!(sliced.pf_rem_ns(), step.pf_rem_ns());
        assert_eq!(sliced.stage_ns, step.stage_ns);
        assert_eq!(sliced.other_ns, step.other_ns);
        assert_eq!(sliced.total_ns, step.total_ns);
        assert!(sliced.pf_closes());
        // setup_w 3 ms inside other 6 ms, first_dense 4 ms inside dense 4 ms.
        assert!(sliced.companions_close());
        // A companion wider than the window it slices is a defect (its hold mark
        // landed in a window it does not own).
        assert!(!sliced.with_slices([7_000_000, 4_000_000]).companions_close());
        assert!(!sliced.with_slices([3_000_000, 5_000_000]).companions_close());
        // The zeros a lane without the companion marks reads are vacuously fine.
        assert!(step.companions_close());
        let line = sliced.line();
        assert!(
            line.contains("pf_setup_w_ms=3.000 pf_first_dense_ms=4.000 pfp_stage_ms=0.000 "),
            "{line}"
        );
    }

    #[test]
    fn the_pf_split_leaves_every_existing_field_byte_identical() {
        // Append-only: the per-forward line up to and including kv_rest_ms must
        // be byte-identical with and without the PF block, and only the appended
        // block differs.
        let named = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000];
        let plain = PrefillStageStep::account(8, named, 21_000_000, 43, 486, 0)
            .with_parts([2_000_000, 1_000_000, 1_000_000])
            .with_rest_parts([500_000, 300_000, 3_500_000])
            .with_kv_parts([2_000_000, 1_000_000, 1_500_000]);
        let split = plain.with_pf_parts([1_200_000, 800_000, 1_500_000]);
        let prefix = |s: &str| {
            s.split(" kv_rest_ms=")
                .next()
                .map(|h| format!("{h} kv_rest_ms=0.500"))
                .unwrap_or_default()
        };
        assert_eq!(prefix(&split.line()), prefix(&plain.line()));
        let after = |s: &str| s.split(" kv_rest_ms=").nth(1).unwrap_or_default().to_string();
        assert!(after(&plain.line()).starts_with("0.500 pf_prologue_ms=0.000 "), "{}", plain.line());
        assert!(
            after(&split.line()).starts_with(
                "0.500 pf_prologue_ms=1.200 pf_setup_kv_ms=0.800 pf_final_ms=1.500 \
                 pf_rem_ms=0.000 pf_setup_w_ms=0.000 pf_first_dense_ms=0.000 "
            ),
            "{}",
            split.line()
        );
    }

    #[test]
    fn the_pf_split_averages_with_its_segment() {
        let mut acc = PrefillStageAcc::default();
        assert_eq!(acc.pf_parts_mean_ms(), [0.0; N_PF_PARTS + 1]);
        assert_eq!(acc.slices_mean_ms(), [0.0; N_SL]);
        for _ in 0..2 {
            acc.add(
                &PrefillStageStep::account(
                    8,
                    [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
                    21_000_000,
                    43,
                    486,
                    0,
                )
                .with_parts([2_000_000, 1_000_000, 1_000_000])
                .with_rest_parts([500_000, 300_000, 3_500_000])
                .with_pf_parts([1_200_000, 800_000, 1_500_000])
                .with_slices([2_000_000, 4_000_000]),
            );
        }
        assert_eq!(acc.pf_parts_ns, [2_400_000, 1_600_000, 3_000_000]);
        assert_eq!(acc.pf_parts_mean_ms(), [1.2, 0.8, 1.5, 0.0]);
        assert_eq!(acc.sl_ns, [4_000_000, 8_000_000]);
        assert_eq!(acc.slices_mean_ms(), [2.0, 4.0]);
        let line = acc.summary_line();
        assert!(
            line.contains(
                "kv_rest_ms=5.000 pf_prologue_ms=1.200 pf_setup_kv_ms=0.800 \
                 pf_final_ms=1.500 pf_rem_ms=0.000 pf_setup_w_ms=2.000 \
                 pf_first_dense_ms=4.000 "
            ),
            "{line}"
        );
        // The identity a parser can assert on any summary line (to within the
        // float print's own rounding): the slices tile prologue_final.
        let f = acc.pf_parts_mean_ms();
        let r = acc.rest_parts_mean_ms();
        assert!(
            (f[..N_PF_PARTS].iter().sum::<f64>() + f[N_PF_PARTS] - r[REST_PF]).abs() < 1e-9,
            "{f:?} vs {r:?}"
        );
    }

    #[test]
    fn the_pfp_split_is_a_third_classification_inside_the_prologue_and_adds_up() {
        // prologue_final 23.5 ms of a 21 ms forward whose other reads 6 ms; the
        // prologue slice is 20 ms and the pf_prologue split names 10 of them.
        let named = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000];
        let plain = PrefillStageStep::account(8, named, 21_000_000, 43, 486, 0)
            .with_rest_parts([500_000, 300_000, 3_500_000])
            .with_pf_parts([2_000_000, 500_000, 1_000_000]);
        let split = plain.with_pfp_parts([400_000, 300_000, 200_000, 0, 100_000]);
        // The five parts are windows of pf_prologue: nothing the two cuts above
        // read may move, and the prologue slice keeps its own reading.
        assert_eq!(split.pf_parts_ns, plain.pf_parts_ns, "the PF slices keep their windows");
        assert_eq!(split.rest_parts_ns, plain.rest_parts_ns);
        assert_eq!(split.stage_ns, plain.stage_ns, "no named stage may move");
        assert_eq!(split.other_ns, plain.other_ns);
        assert_eq!(split.total_ns, plain.total_ns);
        assert_eq!(split.prologue_ns(), 2_000_000);
        assert_eq!(split.pfp_parts_sum_ns(), 1_000_000);
        assert_eq!(split.pfp_rem_ns(), 1_000_000);
        assert!(split.pfp_closes(), "stage + embed + pgt + mask + block + rem == prologue");
        assert!(split.pf_closes(), "the prologue_final identity is untouched");
        assert!(split.rest_closes());
        assert!(split.other_closes());
        // Field order on the line: appended after pf_first_dense_ms, in
        // PFP_PART_NAMES order, the computed residual last.
        assert_eq!(PFP_PART_NAMES, ["stage", "embed", "pgt", "mask", "block"]);
        let line = split.line();
        assert!(
            line.contains("pf_first_dense_ms=0.000 pfp_stage_ms=0.400 pfp_embed_ms=0.300 pfp_pgt_ms=0.200 pfp_mask_ms=0.000 pfp_block_ms=0.100 pfp_rem_ms=1.000 ep_cycle_ms=3.000 ep_disp_issue_ms=0.000 ep_disp_wait_ms=0.000 ep_comb_issue_ms=0.000 ep_comb_wait_ms=0.000 ep_rem_ms=0.000 pgt_grow_ms=0.000 pgt_prep_ms=0.000 pgt_sl_bt_ms=0.000 pgt_dense_bt_ms=0.000 pgt_rem_ms=0.200 ffn_hc_ms=0.000 ffn_norm_ms=0.000 \
                 ffn_router_ms=0.000 ffn_route_ms=0.000 ffn_shexp_ms=0.000 ffn_rem_ms=0.000 ("),
            "{line}"
        );
        let pos = |k: &str| line.find(k).unwrap_or_else(|| panic!("{k} missing: {line}"));
        for pair in [
            ("pf_first_dense_ms=", "pfp_stage_ms="),
            ("pfp_stage_ms=", "pfp_embed_ms="),
            ("pfp_embed_ms=", "pfp_pgt_ms="),
            ("pfp_pgt_ms=", "pfp_mask_ms="),
            ("pfp_mask_ms=", "pfp_block_ms="),
            ("pfp_block_ms=", "pfp_rem_ms="),
        ] {
            assert!(pos(pair.0) < pos(pair.1), "{} must precede {}: {line}", pair.0, pair.1);
        }
        // A lane without the part marks keeps zeros and the whole slice reads as
        // the residual -- the shape is lane-independent, exactly like the two
        // splits above (this is also what a block that never reaches the opening
        // prologue's marks reads).
        assert_eq!(plain.pfp_parts_ns, [0; N_PFP_PARTS]);
        assert_eq!(plain.pfp_rem_ns(), plain.prologue_ns());
        assert!(plain.pfp_closes());
        // A partially split slice leaves the rest in the residual instead of
        // re-labelling it, and an EMPTY part is legal: mask is 0 on every chunked
        // prefill lane by construction (the prewrite gate needs dec_shaped).
        let partial = plain.with_pfp_parts([300_000, 0, 0, 0, 0]);
        assert_eq!(partial.pfp_parts_sum_ns(), 300_000);
        assert_eq!(partial.pfp_rem_ns(), 1_700_000);
        assert!(partial.pfp_closes());
        let mask_empty = plain.with_pfp_parts([400_000, 300_000, 200_000, 0, 100_000]);
        assert_eq!(mask_empty.pfp_parts_ns[PFP_MASK], 0);
        assert!(mask_empty.pfp_closes());
    }

    #[test]
    fn the_pfp_split_saturates_and_the_closure_check_is_not_vacuous() {
        // prologue 100 ms, parts 100.5 ms: a part counted twice (a mark on a
        // window pf_prologue does not own, e.g. a later block's prologue) makes
        // the sum exceed the slice. The residual saturates at zero and the
        // closure check reports it instead of hiding it; the line still prints.
        let base = PrefillStageStep::account(1, [0, 0, 0, 0, 0], 0, 1, 4, 0)
            .with_rest_parts([0, 0, 100_000_000])
            .with_pf_parts([100_000_000, 0, 0]);
        assert_eq!(base.pfp_tolerance_ns(), 1_000_000);
        let over = base.with_pfp_parts([20_000_000, 20_000_000, 20_000_000, 20_000_000, 20_500_000]);
        assert_eq!(over.pfp_parts_sum_ns(), 100_500_000);
        assert_eq!(over.pfp_rem_ns(), 0);
        assert!(over.pfp_closes(), "0.5 percent of re-rounding closes: {}", over.line());
        let double = base.with_pfp_parts([40_000_000, 40_000_000, 40_000_000, 0, 0]);
        assert_eq!(double.pfp_parts_sum_ns(), 120_000_000);
        assert_eq!(double.pfp_rem_ns(), 0);
        assert!(!double.pfp_closes(), "parts above pf_prologue must fail");
        assert!(double.line().contains("pfp_rem_ms=0.000"), "{}", double.line());
        // An empty prologue saturates at zero rather than wrapping.
        let empty = PrefillStageStep::default().with_pfp_parts([1, 1, 1, 1, 1]);
        assert_eq!(empty.prologue_ns(), 0);
        assert_eq!(empty.pfp_rem_ns(), 0);
        assert!(!empty.pfp_closes(), "{}", empty.line());
    }

    #[test]
    fn the_pfp_split_leaves_every_existing_field_byte_identical() {
        // Append-only: the per-forward line up to and including pf_first_dense_ms
        // must be byte-identical with and without the pf_prologue block, and only
        // the appended block differs.
        let named = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000];
        let plain = PrefillStageStep::account(8, named, 21_000_000, 43, 486, 0)
            .with_parts([2_000_000, 1_000_000, 1_000_000])
            .with_rest_parts([500_000, 300_000, 3_500_000])
            .with_kv_parts([2_000_000, 1_000_000, 1_500_000])
            .with_pf_parts([2_000_000, 500_000, 1_000_000])
            .with_slices([3_000_000, 4_000_000]);
        let split = plain.with_pfp_parts([400_000, 300_000, 200_000, 0, 100_000]);
        let prefix = |s: &str| {
            s.split(" pf_first_dense_ms=")
                .next()
                .map(|h| format!("{h} pf_first_dense_ms=4.000"))
                .unwrap_or_default()
        };
        assert_eq!(prefix(&split.line()), prefix(&plain.line()));
        let after = |s: &str| s.split(" pf_first_dense_ms=").nth(1).unwrap_or_default().to_string();
        assert!(
            after(&plain.line()).starts_with("4.000 pfp_stage_ms=0.000 "),
            "{}",
            plain.line()
        );
        assert!(
            after(&split.line()).starts_with("4.000 pfp_stage_ms=0.400 pfp_embed_ms=0.300 pfp_pgt_ms=0.200 pfp_mask_ms=0.000 pfp_block_ms=0.100 pfp_rem_ms=1.000 "),
            "{}",
            split.line()
        );
    }

    #[test]
    fn the_pfp_split_averages_with_its_segment() {
        let mut acc = PrefillStageAcc::default();
        assert_eq!(acc.pfp_parts_mean_ms(), [0.0; N_PFP_PARTS + 1]);
        for _ in 0..2 {
            acc.add(
                &PrefillStageStep::account(
                    8,
                    [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
                    21_000_000,
                    43,
                    486,
                    0,
                )
                .with_rest_parts([500_000, 300_000, 3_500_000])
                .with_pf_parts([2_000_000, 500_000, 1_000_000])
                .with_pfp_parts([400_000, 300_000, 200_000, 0, 100_000])
                .with_slices([3_000_000, 4_000_000]),
            );
        }
        assert_eq!(acc.pfp_parts_ns, [800_000, 600_000, 400_000, 0, 200_000]);
        assert_eq!(acc.pfp_parts_mean_ms(), [0.4, 0.3, 0.2, 0.0, 0.1, 1.0]);
        let line = acc.summary_line();
        assert!(
            line.contains("pf_first_dense_ms=4.000 pfp_stage_ms=0.400 pfp_embed_ms=0.300 pfp_pgt_ms=0.200 pfp_mask_ms=0.000 pfp_block_ms=0.100 pfp_rem_ms=1.000 "),
            "{line}"
        );
        // The identity a parser can assert on any summary line (to within the
        // float print's own rounding): the parts tile the prologue slice.
        let q = acc.pfp_parts_mean_ms();
        let f = acc.pf_parts_mean_ms();
        assert!(
            (q[..N_PFP_PARTS].iter().sum::<f64>() + q[N_PFP_PARTS] - f[PF_PROLOGUE]).abs() < 1e-9,
            "{q:?} vs {f:?}"
        );
    }

    #[test]
    fn the_pfp_parts_are_read_inside_the_prologue_and_never_add_to_it() {
        // The classification contract the lease reads: five parts, each one a
        // window of pf_prologue, so the sum of the five plus the residual is the
        // slice and NOT one microsecond more. A reader that added the parts to
        // prologue_final (instead of reading them against it) would double count
        // 10 of the 20 ms here, which is what this test refuses.
        let step = PrefillStageStep::account(8, [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000], 21_000_000, 43, 486, 0)
            .with_rest_parts([500_000, 300_000, 3_500_000])
            .with_pf_parts([2_000_000, 500_000, 1_000_000])
            .with_pfp_parts([400_000, 300_000, 200_000, 0, 100_000]);
        assert_eq!(step.pfp_parts_ns.len(), 5);
        assert_eq!(step.pfp_parts_sum_ns() + step.pfp_rem_ns(), step.prologue_ns());
        assert!(step.pfp_parts_sum_ns() <= step.prologue_ns());
        assert!(step.prologue_ns() <= step.pf_ns());
        assert!(step.pf_ns() <= step.other_rest_ns());
        assert!(step.other_rest_ns() <= step.other_ns);
        // The three nested cuts close from the inside out, which is the property
        // a lease checks when it reads the six appended fields.
        assert!(step.pfp_closes());
        assert!(step.pf_closes());
        assert!(step.rest_closes());
        assert!(step.other_closes());
        // The mask part is documented EMPTY on the chunked prefill lane: a step
        // that carries no mask window must still close, with the residual taking
        // the whole slice.
        let no_mask = PrefillStageStep::account(8, [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000], 21_000_000, 43, 486, 0)
            .with_rest_parts([500_000, 300_000, 3_500_000])
            .with_pf_parts([2_000_000, 500_000, 1_000_000]);
        assert_eq!(no_mask.pfp_parts_ns[PFP_MASK], 0);
        assert_eq!(no_mask.pfp_rem_ns(), 2_000_000);
        assert!(no_mask.pfp_closes());
    }

    #[test]
    fn the_attn_split_admits_only_inside_an_attn_window() {
        // The three existing marks are the calls that OPEN the attn window they
        // name, so they admit unconditionally; an added L1 mark admits only while
        // an attn window is already open.
        assert!(attn_mark_admitted(true, None));
        assert!(attn_mark_admitted(true, Some(ST_DENSE as u8)));
        assert!(attn_mark_admitted(true, Some(ST_ATTN as u8)));
        assert!(attn_mark_admitted(false, Some(ST_ATTN as u8)));
        assert!(!attn_mark_admitted(false, None));
        assert!(!attn_mark_admitted(false, Some(ST_KV as u8)));
        assert!(!attn_mark_admitted(false, Some(ST_PF as u8)));
        // The armed body refuses a mark that lands outside an attn window and
        // counts it, instead of inventing a window or stealing another stage's
        // time. No device is needed: the refusal happens before record_event.
        test_install_recorder(8);
        assert!(active());
        mark_body_attn(ATTN_COMP as u8, false);
        assert_eq!(test_attn_refused(), 1);
        assert_eq!(test_attn_host(), [0; N_ATTN_WINDOWS]);
        // With an attn window open the mark is admitted (the event itself needs a
        // device, which is why the counter is what this test reads).
        REC.with(|c| {
            if let Some(rec) = c.borrow_mut().as_mut() {
                rec.tags.push(ST_ATTN as u8);
            }
        });
        mark_body_attn(ATTN_CTRL as u8, false);
        assert_eq!(test_attn_refused(), 1, "admitted, so not refused");
        // An out-of-range part byte is a no-op, never a panic and never a window.
        mark_body_attn(200, true);
        assert_eq!(test_attn_refused(), 1);
        // The host brackets: additive per part, and None or an out-of-range part
        // accumulates nothing.
        let now = std::time::Instant::now();
        for _ in 0..2 {
            attn_lap(
                ATTN_COMP,
                Some(now - std::time::Duration::from_micros(50)),
                Some(now),
            );
        }
        attn_lap(
            ATTN_CALL,
            Some(now - std::time::Duration::from_micros(20)),
            Some(now),
        );
        attn_lap(ATTN_POST, None, Some(now));
        attn_lap(N_ATTN_WINDOWS, Some(now), Some(now));
        let host = test_attn_host();
        assert!(
            (99_000..=101_000).contains(&host[attn_win(ATTN_COMP)]),
            "two 50 us laps: {host:?}"
        );
        assert!(
            (19_000..=21_000).contains(&host[attn_win(ATTN_CALL)]),
            "one 20 us lap: {host:?}"
        );
        assert_eq!(host[attn_win(ATTN_POST)], 0);
        cancel();
        assert_eq!(test_attn_host(), [0; N_ATTN_WINDOWS]);
        assert!(!active());
    }

    #[test]
    fn the_attn_split_is_inert_while_unarmed() {
        // Default off: every call site is a cached bool load and a return, so no
        // event, no clock read, no allocation, and no recorder is installed.
        let before = recorded_marks();
        assert!(!on().unwrap(), "the stage switch must be off in the test process");
        assert_eq!(attn_rung(), AttnRung::Off, "the sub-switch is off unless set");
        assert!(!attn_windows_on());
        assert!(!attn_l1());
        assert_eq!(PREFILL_ATTN_WINDOW_SWITCH, "IG_PREFILL_ATTN_WINDOWS");
        assert!(PREFILL_ATTN_WINDOW_LINE.starts_with("PREFLOW_ATTN_WINDOW"));
        assert!(PREFILL_ATTN_WINDOW_ARMED_LINE.starts_with("PREFLOW_ATTN_WINDOW_ARMED"));
        assert!(PREFILL_ATTN_WINDOW_REFUSED.starts_with("PREFILL_ATTN_WINDOWS_REFUSED"));
        mark_attn_window(ATTN_CTRL);
        mark_attn_window(ATTN_COMP);
        mark_attn_window(ATTN_POST);
        mark_attn_window(N_ATTN_WINDOWS);
        mark_attn_hold(ATTN_PREP);
        mark_attn_hold(ATTN_CALL);
        mark_attn_hold(ATTN_FALLBACK);
        assert_eq!(
            recorded_marks(),
            before,
            "unarmed attn marks must create no event"
        );
        assert!(
            attn_stamp().is_none(),
            "unarmed attn brackets must read no clock"
        );
        assert!(!active(), "unarmed attn marks must not install a recorder");
        assert_eq!(test_attn_host(), [0; N_ATTN_WINDOWS]);
        // The shipped stage tag is untouched by the sub-tag's existence: attn is
        // still tag 2 of 12 and still named "attn" on every line.
        assert_eq!(ST_ATTN, 2);
        assert_eq!(TAG_NAMES[ST_ATTN], "attn");
        assert_eq!(N_TAGS, 12);
    }
    #[test]
    fn the_attn_part_bytes_cannot_leak_into_the_companion_slices() {
        // THE HAZARD, executed through the REAL accumulation ladder (charge_family
        // is the function finish_inner runs, not a copy of it). 46.189 ms recorded
        // in an ST_ATTN window whose part byte is 0 must NOT reach pf_setup_w or
        // pf_first_dense: the companion closure check cannot catch it (46 < 176 and
        // 46 < 90), so the ladder has to refuse it, and it refuses it twice.
        //
        // Direction 1: a part byte inside the companion range (0, 1) on an attn
        // tag. The tag test runs before the slice fallback, so the delta stays in
        // attn and is counted as UNATTRIBUTED (printed) instead of charging a
        // slice.
        for bad in [0u8, 1] {
            let mut w = FamilyWins::zero();
            charge_family(ST_ATTN, bad, PFP_NONE, PGT_NONE, FFN_NONE, 46_189_000, &mut w);
            assert_eq!(
                w.sl, [0; N_SL],
                "byte {bad}: 46 ms must never land in the companion slices"
            );
            assert_eq!(w.win[ST_ATTN], 46_189_000, "byte {bad}: attn keeps its time");
            assert_eq!(w.attn, [0; N_ATTN_WINDOWS], "byte {bad}: no attn window");
            assert_eq!(
                w.attn_unattributed, 1,
                "byte {bad}: reported, never silently absorbed"
            );
            // The same byte on a tag that really owns a companion slice still
            // works, so this is a property of the TAG, not a blanket refusal.
            let mut dense = FamilyWins::zero();
            charge_family(
                ST_DENSE,
                bad,
                PFP_NONE,
                PGT_NONE,
                FFN_NONE,
                90_395_000,
                &mut dense,
            );
            assert_eq!(dense.sl[bad as usize], 90_395_000);
            assert_eq!(dense.win[ST_ATTN], 0);
        }
        // Direction 2 (the second, independent defence): every attn part byte is
        // >= N_SL, so even a ladder WITHOUT the tag branch could not reach the
        // slices through the parts. A renumbering that puts any part below N_SL is
        // therefore caught here, before it can be measured.
        for part in [
            ATTN_PREP,
            ATTN_CTRL,
            ATTN_COMP,
            ATTN_POST,
            ATTN_CALL,
            ATTN_FALLBACK,
        ] {
            assert!(
                part >= N_SL,
                "attn part {part} must be >= N_SL={N_SL} or the sub<N_SL fallback can take it"
            );
            assert!(attn_win_index(part as u8).is_some(), "part {part} names a window");
        }
        // Direction 3: the normal numbering lands in its own window, and the
        // slices stay untouched.
        let mut ok = FamilyWins::zero();
        for (i, part) in [
            ATTN_PREP,
            ATTN_CTRL,
            ATTN_COMP,
            ATTN_POST,
            ATTN_CALL,
            ATTN_FALLBACK,
        ]
        .iter()
        .enumerate()
        {
            charge_family(
                ST_ATTN,
                *part as u8,
                PFP_NONE,
                PGT_NONE,
                FFN_NONE,
                1_000_000,
                &mut ok,
            );
            assert_eq!(ok.attn[i], 1_000_000, "part {part} -> window {i}");
            assert_eq!(ok.attn_n[i], 1);
        }
        assert_eq!(ok.sl, [0; N_SL]);
        assert_eq!(ok.attn_unattributed, 0);
        assert_eq!(ok.win[ST_ATTN], 6_000_000);
        // A byte that is neither: no attn window, no slice, counted.
        let mut odd = FamilyWins::zero();
        charge_family(ST_ATTN, 200, PFP_NONE, PGT_NONE, FFN_NONE, 7, &mut odd);
        assert_eq!(odd.sl, [0; N_SL]);
        assert_eq!(odd.attn_unattributed, 1);
        assert_eq!(odd.win[ST_ATTN], 7);
    }

    #[test]
    fn the_attn_window_count_mismatch_is_reported_not_tolerated() {
        // The counts are structural, so a silent branch change (a run that took
        // neither the call nor the fallback branch, a layer that skipped the
        // compressor marks) is detected instead of averaged in.
        let ok = [43u32, 43, 43, 43, 344, 0];
        assert!(attn_counts_ok(true, 43, 8, &ok));
        // A fallback run is NOT a mismatch: it is the same run on the other branch.
        assert!(attn_counts_ok(true, 43, 8, &[43, 43, 43, 43, 336, 8]));
        // 336 call windows and no fallback window: 8 runs recorded nothing.
        let lost = [43u32, 43, 43, 43, 336, 0];
        assert!(!attn_counts_ok(true, 43, 8, &lost), "344 expected, 336 read");
        // A missing compressor mark: the 43 layer windows are not all there.
        assert!(!attn_counts_ok(true, 43, 8, &[43, 43, 42, 43, 344, 0]));
        // L1 counts on an L0a rep, and L0a counts on an L1 rep.
        assert!(!attn_counts_ok(true, 43, 8, &[43, 0, 0, 0, 344, 0]));
        assert!(!attn_counts_ok(false, 43, 8, &ok));
        // 7 sequences would make the run count 301, so the same 344 is a mismatch
        // there: the expectation follows layers x seqs, it is not a constant.
        assert!(!attn_counts_ok(true, 43, 7, &ok));
        // And the line carries the verdict.
        let w = [2_100_000u64, 86_000, 13_800_000, 900_000, 29_303_000, 0];
        let mut host = [0u64; N_ATTN_WINDOWS];
        host[attn_win(ATTN_COMP)] = 13_700_000;
        host[attn_win(ATTN_CALL)] = 5_100_000;
        let text = attn_window_text(&w, &lost, &host, 46_189_000, 2853, 0, 0, 43, 8, true, false, &[0; N_ATTN_HOST_SPLIT], 0);
        assert!(text.contains("counts_ok=0"), "{text}");
        assert!(text.contains("call_n=336"), "{text}");
    }

    #[test]
    fn the_attn_fallback_tag_is_reported_when_it_fires() {
        // 8 runs of one layer took the gate-open per-token branch: their windows
        // are named fallback, not call, and the line says so (fallback_n=8,
        // fallback_ms > 0) while the call+fallback sum still equals layers x seqs.
        let w = [2_100_000u64, 86_000, 13_800_000, 900_000, 29_302_000, 4_200_000];
        let n = [43u32, 43, 43, 43, 336, 8];
        let mut host = [0u64; N_ATTN_WINDOWS];
        host[attn_win(ATTN_COMP)] = 13_700_000;
        host[attn_win(ATTN_CALL)] = 5_000_000;
        let text = attn_window_text(&w, &n, &host, 50_388_000, 2853, 0, 0, 43, 8, true, false, &[0; N_ATTN_HOST_SPLIT], 0);
        assert!(
            text.contains("fallback_ms=4.200000 fallback_n=8"),
            "the fallback window is named and priced: {text}"
        );
        assert!(text.contains("call_ms=29.302000 call_n=336"), "{text}");
        assert!(
            text.contains("counts_ok=1"),
            "the two branches cover 344 runs: {text}"
        );
        assert!(text.contains("rem_ms=0.000000"), "{text}");
        // A refused mark (a stray call site that landed outside an attn window) is
        // counted on the line as well.
        let refused = attn_window_text(&w, &n, &host, 50_388_000, 2853, 1, 0, 43, 8, true, false, &[0; N_ATTN_HOST_SPLIT], 0);
        assert!(refused.contains("refused=1"), "{refused}");
        // An unattributed window (a part byte that named no window) is reported and
        // breaks the tiling by exactly its own time.
        let un = attn_window_text(&w, &n, &host, 50_395_000, 2853, 0, 1, 43, 8, true, false, &[0; N_ATTN_HOST_SPLIT], 0);
        assert!(un.contains("unattributed_n=1"), "{un}");
        assert!(un.contains("rem_ms=0.007000"), "{un}");
    }
    #[test]
    fn the_attn_split_names_six_windows_and_closes_on_synthetic_numbers() {
        // Pure arithmetic, no device. One 43-layer, 8-sequence forward whose attn
        // field is the lease's 46.189 ms, cut the way the preregistration says:
        // 2.100 prep + 0.086 ctrl + 13.800 comp + 0.900 post + 29.303 call (344
        // windows) + 0 fallback. The two host brackets share the two device
        // boundaries, and the control reads 2.0 us/window (the record floor).
        assert_eq!(ATTN_WINDOW_NAMES.len(), N_ATTN_WINDOWS);
        assert_eq!(N_ATTN_WINDOWS, 6);
        assert_eq!(ATTN_WINDOW_NAMES[attn_win_index(ATTN_PREP as u8).unwrap()], "prep");
        assert_eq!(ATTN_WINDOW_NAMES[attn_win_index(ATTN_CTRL as u8).unwrap()], "ctrl");
        assert_eq!(ATTN_WINDOW_NAMES[attn_win_index(ATTN_COMP as u8).unwrap()], "comp");
        assert_eq!(ATTN_WINDOW_NAMES[attn_win_index(ATTN_POST as u8).unwrap()], "post");
        assert_eq!(ATTN_WINDOW_NAMES[attn_win_index(ATTN_CALL as u8).unwrap()], "call");
        assert_eq!(
            ATTN_WINDOW_NAMES[attn_win_index(ATTN_FALLBACK as u8).unwrap()],
            "fallback"
        );
        let w = [2_100_000u64, 86_000, 13_800_000, 900_000, 29_303_000, 0];
        let n = [43u32, 43, 43, 43, 344, 0];
        let mut host = [0u64; N_ATTN_WINDOWS];
        host[attn_win(ATTN_COMP)] = 13_700_000;
        host[attn_win(ATTN_CALL)] = 5_100_000;
        let text = attn_window_text(&w, &n, &host, 46_189_000, 2861, 0, 0, 43, 8, true, false, &[0; N_ATTN_HOST_SPLIT], 0);
        assert!(
            text.starts_with(
                "ds: PREFLOW_ATTN_WINDOW forwards=1 warm=0 rung=L1 layers=43 seqs=8 marks=2861 \
                 l1_marks=129 attn_n=516 refused=0 unattributed_n=0 counts_ok=1 \
                 names=prep,ctrl,comp,post,call,fallback "
            ),
            "{text}"
        );
        assert!(text.contains("prep_ms=2.100000 prep_n=43"), "{text}");
        assert!(text.contains("ctrl_ms=0.086000 ctrl_n=43"), "{text}");
        assert!(text.contains("comp_ms=13.800000 comp_n=43"), "{text}");
        assert!(text.contains("post_ms=0.900000 post_n=43"), "{text}");
        assert!(text.contains("call_ms=29.303000 call_n=344"), "{text}");
        assert!(text.contains("fallback_ms=0.000000 fallback_n=0"), "{text}");
        assert!(
            text.contains("sum_dev_ms=46.189000 attn_ms=46.189000 rem_ms=0.000000"),
            "the six windows tile attn exactly: {text}"
        );
        assert!(text.contains("ctrl_pw_us=2.000"), "{text}");
        assert!(
            text.contains(
                "host_comp_ms=13.700000 host_call_ms=5.100000 host_call_head_ms=0.000000 \
                 host_call_tail_ms=0.000000 host_split_n=0 host_call_split_rem_ms=5.100000 \
                 brackets_ms=18.800000"
            ),
            "{text}"
        );
        // L0a: only the three marks that already existed recorded, so prep IS the
        // whole layer front (2.100+0.086+13.800+0.900 = 16.886), call is unchanged,
        // ctrl/comp/post read 0.000 with n=0, and the forward has 387 attn windows
        // and 0 added marks. The rung is printed, so the two cannot be confused.
        let l0a = [16_886_000u64, 0, 0, 0, 29_303_000, 0];
        let l0a_n = [43u32, 0, 0, 0, 344, 0];
        let text0 = attn_window_text(
            &l0a,
            &l0a_n,
            &[0; N_ATTN_WINDOWS],
            46_189_000,
            2732,
            0,
            0,
            43,
            8,
            false,
            false,
            &[0; N_ATTN_HOST_SPLIT],
            0,
        );
        assert!(text0.contains("rung=L0a"), "{text0}");
        assert!(text0.contains("l1_marks=0 attn_n=387"), "{text0}");
        assert!(text0.contains("ctrl_ms=0.000000 ctrl_n=0"), "{text0}");
        assert!(text0.contains("comp_ms=0.000000 comp_n=0"), "{text0}");
        assert!(text0.contains("post_ms=0.000000 post_n=0"), "{text0}");
        assert!(text0.contains("prep_ms=16.886000 prep_n=43"), "{text0}");
        assert!(text0.contains("rem_ms=0.000000"), "{text0}");
        // The switch contract: 1/true = L1, l0a = L0a, unset/empty/0 = off, and
        // every other value is the named refusal (never read as "off").
        assert_eq!(parse_attn_switch(None).unwrap(), AttnRung::Off);
        assert_eq!(parse_attn_switch(Some("")).unwrap(), AttnRung::Off);
        assert_eq!(parse_attn_switch(Some("0")).unwrap(), AttnRung::Off);
        assert_eq!(parse_attn_switch(Some("1")).unwrap(), AttnRung::L1);
        assert_eq!(parse_attn_switch(Some("true")).unwrap(), AttnRung::L1);
        assert_eq!(parse_attn_switch(Some("l0a")).unwrap(), AttnRung::L0a);
        let refused = parse_attn_switch(Some("l1"));
        assert!(refused.is_err(), "a typo must be refused, not read as off");
        assert!(
            refused.unwrap_err().starts_with(PREFILL_ATTN_WINDOW_REFUSED),
            "the refusal is named"
        );
        // The residue is SIGNED, in both directions: a forward whose windows do
        // not reach attn reads positive, one whose windows exceed it reads
        // negative. Neither is clamped to a reassuring zero.
        let long = attn_window_text(&w, &n, &host, 46_500_000, 2861, 0, 0, 43, 8, true, false, &[0; N_ATTN_HOST_SPLIT], 0);
        assert!(long.contains("rem_ms=0.311000"), "{long}");
        let short = attn_window_text(&w, &n, &host, 46_000_000, 2861, 0, 0, 43, 8, true, false, &[0; N_ATTN_HOST_SPLIT], 0);
        assert!(short.contains("rem_ms=-0.189000"), "{short}");
        let over = attn_window_text(
            &[0, 0, 60_000_000, 0, 0, 0],
            &[0, 0, 43, 0, 0, 0],
            &host,
            46_189_000,
            2,
            0,
            0,
            43,
            8,
            true,
            true,
            &[0; N_ATTN_HOST_SPLIT],
            0,
        );
        assert!(over.contains("rem_ms=-13.811000"), "{over}");
        assert!(over.contains("warm=1"), "{over}");
    }
    #[test]
    fn the_call_split_tiles_the_call_bracket_from_its_two_existing_stamps() {
        test_install_recorder(8);
        let t0 = std::time::Instant::now();
        attn_call_open(Some(t0));
        let mid = t0 + std::time::Duration::from_micros(30);
        attn_call_head_at(mid);
        let t1 = t0 + std::time::Duration::from_micros(100);
        attn_lap(ATTN_CALL, Some(t0), Some(t1));
        let (split, n) = test_attn_call_split();
        assert_eq!(n, 1, "one call recorded its boundary");
        assert_eq!(split[ATTN_CALL_HEAD], 30_000);
        assert_eq!(split[ATTN_CALL_TAIL], 70_000);
        assert_eq!(test_attn_host()[attn_win(ATTN_CALL)], 100_000);
        // The two halves tile the ONE host bracket exactly: head starts at the
        // call's opening stamp and tail ends at its closing stamp, so no second
        // closing clock is read and the residue is zero.
        assert_eq!(
            split[ATTN_CALL_HEAD] + split[ATTN_CALL_TAIL],
            test_attn_host()[attn_win(ATTN_CALL)]
        );
        // A per-token call records no boundary: the total still lands in call,
        // and head/tail do not borrow the previous call's boundary.
        attn_lap(
            ATTN_CALL,
            Some(t1),
            Some(t1 + std::time::Duration::from_micros(5)),
        );
        let (split2, n2) = test_attn_call_split();
        assert_eq!(n2, 1);
        assert_eq!(split2, split);
        // A boundary with no open bracket (a decode-side invocation) is a no-op.
        attn_call_head_at(t1 + std::time::Duration::from_micros(10));
        assert_eq!(test_attn_call_split().1, 1);
        // The line carries both halves and the signed residue; with split_n ==
        // call_n the residue reads exactly zero.
        let w = [0u64, 0, 0, 0, 100_000, 0];
        let nwin = [0u32, 0, 0, 0, 344, 0];
        let mut host = [0u64; N_ATTN_WINDOWS];
        host[attn_win(ATTN_CALL)] = 100_000;
        let line = attn_window_text(
            &w,
            &nwin,
            &host,
            100_000,
            129,
            0,
            0,
            43,
            8,
            true,
            false,
            &[30_000, 70_000],
            344,
        );
        assert!(
            line.contains(
                "host_call_ms=0.100000 host_call_head_ms=0.030000 host_call_tail_ms=0.070000 host_split_n=344 host_call_split_rem_ms=0.000000"
            ),
            "{line}"
        );
        // split_n < call_n is visible: the split covers only the calls that
        // recorded a boundary, and the residue is then NOT a closure check.
        let partial = attn_window_text(
            &w,
            &nwin,
            &host,
            100_000,
            129,
            0,
            0,
            43,
            8,
            true,
            false,
            &[30_000, 0],
            1,
        );
        assert!(partial.contains("host_split_n=1 host_call_split_rem_ms=0.070000"), "{partial}");
        cancel();
        assert_eq!(test_attn_call_split(), ([0; N_ATTN_HOST_SPLIT], 0));
    }
    #[test]
    fn the_kv_split_is_a_second_classification_and_adds_up() {
        // kv 5 ms of a 21 ms forward, sliced 2 + 1 + 1.5 ms: the slices are
        // windows of the SAME kv sum, so kv, other and total must not move and
        // the residual is the compressor/indexer recursion window (0.5 ms).
        let named = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000];
        let plain = PrefillStageStep::account(8, named, 21_000_000, 43, 486, 0);
        let split = plain.with_kv_parts([2_000_000, 1_000_000, 1_500_000]);
        assert_eq!(split.stage_ns, plain.stage_ns, "kv keeps its window set");
        assert_eq!(split.kv_ns(), 5_000_000);
        assert_eq!(split.other_ns, plain.other_ns, "other must not move");
        assert_eq!(split.total_ns, plain.total_ns);
        assert_eq!(split.named_ns(), plain.named_ns());
        assert_eq!(split.kv_parts_sum_ns(), 4_500_000);
        assert_eq!(split.kv_rest_ns(), 500_000);
        assert!(split.kv_closes(), "kv_store + kv_mirror + ring_push + kv_rest == kv");
        // Field order on the line: the kv block is appended after the
        // other-rest block (append-only), and inside it the parts come in
        // KV_PART_NAMES order followed by the computed residual.
        assert_eq!(KV_PART_NAMES, ["store", "mirror", "ring_push"]);
        let line = split.line();
        assert!(
            line.contains(
                "other_rest_ms=6.000 seam_ms=0.000 unrope_ms=0.000 prologue_final_ms=0.000 \
                 other_rest_rem_ms=6.000 kv_store_ms=2.000 kv_mirror_ms=1.000 \
                 ring_push_ms=1.500 kv_rest_ms=0.500 "
            ),
            "{line}"
        );
        let pos = |k: &str| line.find(k).unwrap_or_else(|| panic!("{k} missing: {line}"));
        for pair in [
            ("other_rest_ms=", "seam_ms="),
            ("seam_ms=", "unrope_ms="),
            ("unrope_ms=", "prologue_final_ms="),
            ("prologue_final_ms=", "other_rest_rem_ms="),
            ("other_rest_rem_ms=", "kv_store_ms="),
            ("kv_store_ms=", "kv_mirror_ms="),
            ("kv_mirror_ms=", "ring_push_ms="),
            ("ring_push_ms=", "kv_rest_ms="),
        ] {
            assert!(pos(pair.0) < pos(pair.1), "{} must precede {}: {line}", pair.0, pair.1);
        }
        // A step that never saw the kv marks (another lane, a unit test) keeps
        // zeros, and then the residual is the whole kv: the field shape is
        // lane-independent.
        assert_eq!(plain.kv_parts_ns, [0; N_KV_PARTS]);
        assert_eq!(plain.kv_rest_ns(), plain.kv_ns());
        assert!(plain.kv_closes());
    }

    #[test]
    fn the_kv_split_saturates_and_the_closure_check_is_not_vacuous() {
        // A slice counted twice (the one bug this split can have: a part summed
        // from a window that is not kv's) makes the parts exceed kv. The
        // residual saturates at zero and the closure check reports it instead
        // of hiding it; the line still prints.
        let step = PrefillStageStep::account(1, [0, 0, 0, 0, 100], 100, 1, 4, 0)
            .with_kv_parts([60, 60, 60]);
        assert_eq!(step.kv_ns(), 100);
        assert_eq!(step.kv_parts_sum_ns(), 180);
        assert_eq!(step.kv_rest_ns(), 0);
        assert!(!step.kv_closes(), "parts above kv must fail the closure");
        assert!(step.line().contains("kv_rest_ms=0.000"), "{}", step.line());
    }

    #[test]
    fn the_rest_split_names_the_parts_in_order_and_adds_up() {
        // other = 21 - 15 = 6 ms; the other split names 2 + 1 + 1, leaving
        // other_rest = 2 ms; the other-rest split names 1 + 0.3 + 0.7 of it,
        // so the remainder is zero and the segment is fully decomposed.
        let step = PrefillStageStep::account(
            8,
            [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
            21_000_000,
            43,
            486,
            0,
        )
        .with_parts([2_000_000, 1_000_000, 1_000_000])
        .with_rest_parts([1_000_000, 300_000, 700_000]);
        assert_eq!(step.other_ns, 6_000_000);
        assert_eq!(step.parts_sum_ns(), 4_000_000);
        assert_eq!(step.other_rest_ns(), 2_000_000, "other_rest keeps its definition");
        assert_eq!(step.rest_parts_sum_ns(), 2_000_000);
        assert_eq!(step.other_rest_rem_ns(), 0);
        assert!(step.other_closes());
        assert!(step.rest_closes(), "seam + unrope + prologue_final + rem == other_rest");
        let line = step.line();
        assert!(
            line.contains(
                "ffn_ms=2.000 ep_ms=1.000 ltail_ms=1.000 other_rest_ms=2.000 seam_ms=1.000 \
                 unrope_ms=0.300 prologue_final_ms=0.700 other_rest_rem_ms=0.000 "
            ),
            "{line}"
        );
        // A partial split leaves the remainder in other_rest_rem instead of
        // re-labelling it, and a step with no rest parts reads the whole
        // segment as the remainder (the other split's own rule).
        let partial = step.with_rest_parts([1_000_000, 0, 0]);
        assert_eq!(partial.rest_parts_sum_ns(), 1_000_000);
        assert_eq!(partial.other_rest_rem_ns(), 1_000_000);
        assert!(partial.rest_closes());
        let none = step.with_rest_parts([0; N_REST_PARTS]);
        assert_eq!(none.other_rest_rem_ns(), none.other_rest_ns());
        assert!(none.rest_closes());
    }

    #[test]
    fn the_rest_split_tolerance_is_one_percent_and_not_vacuous() {
        // other_rest = 2 ms. The re-rounding of the added cuts plus other's own
        // residual rounding can put the three parts a little above the segment,
        // so an excess inside 1 percent still closes; a larger excess is a part
        // mark on a named window and must fail.
        let base = PrefillStageStep::account(
            8,
            [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
            21_000_000,
            43,
            486,
            0,
        )
        .with_parts([2_000_000, 1_000_000, 1_000_000]);
        assert_eq!(base.other_rest_ns(), 2_000_000);
        assert_eq!(base.rest_tolerance_ns(), 20_000);
        // 0.5 percent above the segment: inside the tolerance.
        let rounded = base.with_rest_parts([1_000_000, 300_000, 710_000]);
        assert_eq!(rounded.other_rest_rem_ns(), 0);
        assert!(rounded.rest_closes(), "{}", rounded.line());
        // 5 percent above: outside it, and the printed remainder stays 0; the
        // check is what a parser must assert.
        let drifted = base.with_rest_parts([1_000_000, 600_000, 500_000]);
        assert_eq!(drifted.other_rest_rem_ns(), 0);
        assert!(!drifted.rest_closes(), "{}", drifted.line());
        // A part sum BELOW the segment always closes (the saturating residual
        // absorbs it), which is also what a lane that arms fewer marks reads.
        let short = base.with_rest_parts([0, 0, 0]);
        assert_eq!(short.other_rest_rem_ns(), 2_000_000);
        assert!(short.rest_closes());
    }

    #[test]
    fn the_two_new_splits_leave_every_existing_field_byte_identical() {
        // Both splits are nested slices of an existing term: the five named
        // stages, other, total, the other split's own three parts and
        // other_rest must all be the same values with and without them, and the
        // line up to other_rest_ms must be byte-identical.
        let named = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000];
        let plain = PrefillStageStep::account(8, named, 21_000_000, 43, 486, 0)
            .with_parts([2_000_000, 1_000_000, 1_000_000]);
        let split = plain
            .with_rest_parts([1_000_000, 300_000, 700_000])
            .with_kv_parts([2_000_000, 1_000_000, 1_500_000]);
        assert_eq!(split.stage_ns, plain.stage_ns);
        assert_eq!(split.other_ns, plain.other_ns);
        assert_eq!(split.total_ns, plain.total_ns);
        assert_eq!(split.parts_ns, plain.parts_ns);
        assert_eq!(split.other_rest_ns(), plain.other_rest_ns());
        let prefix_of = |s: &str| {
            s.split(" other_rest_ms=")
                .next()
                .unwrap_or_default()
                .to_string()
        };
        assert_eq!(prefix_of(&split.line()), prefix_of(&plain.line()));
        let after = |s: &str| s.split(" other_rest_ms=").nth(1).unwrap_or_default().to_string();
        // other_rest itself is the same number in both lines (it is defined by
        // the first split alone); only the two appended blocks differ.
        assert!(after(&plain.line()).starts_with("2.000 seam_ms=0.000 "), "{}", plain.line());
        assert!(
            after(&split.line()).starts_with(
                "2.000 seam_ms=1.000 unrope_ms=0.300 prologue_final_ms=0.700 \
                 other_rest_rem_ms=0.000 kv_store_ms=2.000 kv_mirror_ms=1.000 \
                 ring_push_ms=1.500 kv_rest_ms=0.500 "
            ),
            "{}",
            split.line()
        );
        // The first split's own closure is untouched by either new one.
        assert!(split.other_closes());
    }

    #[test]
    fn the_two_new_splits_average_with_their_segments() {
        let mut acc = PrefillStageAcc::default();
        assert_eq!(acc.rest_parts_mean_ms(), [0.0; N_REST_PARTS + 1]);
        assert_eq!(acc.kv_parts_mean_ms(), [0.0; N_KV_PARTS + 1]);
        for _ in 0..2 {
            acc.add(
                &PrefillStageStep::account(
                    8,
                    [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
                    21_000_000,
                    43,
                    486,
                    0,
                )
                .with_parts([2_000_000, 1_000_000, 1_000_000])
                .with_rest_parts([1_000_000, 300_000, 700_000])
                .with_kv_parts([2_000_000, 1_000_000, 1_500_000]),
            );
        }
        assert_eq!(acc.rest_parts_ns, [2_000_000, 600_000, 1_400_000]);
        assert_eq!(acc.rest_parts_mean_ms(), [1.0, 0.3, 0.7, 0.0]);
        assert_eq!(acc.kv_parts_ns, [4_000_000, 2_000_000, 3_000_000]);
        assert_eq!(acc.kv_parts_mean_ms(), [2.0, 1.0, 1.5, 0.5]);
        let line = acc.summary_line();
        assert!(
            line.contains(
                "bad=0 ffn_ms=2.000 ep_ms=1.000 ltail_ms=1.000 other_rest_ms=2.000 \
                 seam_ms=1.000 unrope_ms=0.300 prologue_final_ms=0.700 \
                 other_rest_rem_ms=0.000 kv_store_ms=2.000 kv_mirror_ms=1.000 \
                 ring_push_ms=1.500 kv_rest_ms=0.500 "
            ),
            "{line}"
        );
        // The two identities a parser can assert on any summary line (to
        // within the float print's own rounding).
        let m = acc.mean_ms();
        assert!(
            (m[0] + m[1] + m[2] + m[3] + m[4] + m[N_NAMED] - m[N_NAMED + 1]).abs() < 1e-9,
            "{m:?}"
        );
        let r = acc.rest_parts_mean_ms();
        assert!(
            (r[..N_REST_PARTS].iter().sum::<f64>() + r[N_REST_PARTS]
                - acc.parts_mean_ms()[N_PARTS])
                .abs()
                < 1e-9,
            "{r:?}"
        );
    }

    #[test]
    fn the_disarmed_path_records_nothing() {
        // The test process never exports the switch; the latch is off and the
        // whole API must be inert: no recorder, no event, no query.
        assert!(!on().unwrap(), "the switch must be off in the test process");
        let before = recorded_marks();
        let scope = begin_batch([128usize, 128, 128, 128].into_iter()).unwrap();
        assert!(scope.is_none(), "a disarmed forward must not open a recorder");
        for _ in 0..16 {
            mark(ST_DENSE);
            mark(ST_KV);
            mark(ST_ATTN);
            note_layer();
        }
        mark(ST_PLAN);
        mark(ST_EXPERT);
        mark(ST_OTHER);
        // The other split's three marks are armed by the SAME switch, so they
        // must be just as inert (no event, no recorder) while it is off; the
        // other-rest split's three marks and the kv slices are armed by it too.
        for tag in N_NAMED..N_TAGS {
            mark(tag);
        }
        for part in 0..N_KV_PARTS {
            mark_kv(part);
        }
        // The prologue_final split's three slice marks, its two companion slices
        // and the layer-entry dense mark are armed by the SAME switch, so they are
        // just as inert (no event, no recorder) while it is off.
        for part in 0..N_PF_PARTS {
            mark_pf(part);
        }
        for slice in 0..N_SL {
            mark_slice(slice);
            mark_slice_end();
        }
        mark_first_dense();
        // The pf_prologue split's five part marks are armed by the SAME switch,
        // so they are just as inert while it is off.
        for part in 0..N_PFP_PARTS {
            mark_pfp(part);
        }
        // An out-of-range slice is a no-op, never a panic and never an event.
        mark_pf(N_PF_PARTS);
        mark_slice(N_SL);
        mark_kv(N_KV_PARTS);
        mark_pfp(N_PFP_PARTS);
        assert_eq!(recorded_marks(), before);
        assert!(!active());
        // A decode shape (and an empty one) goes through the section-end hook
        // without touching the accumulator.
        assert!(begin_batch([1usize, 1, 1].into_iter()).unwrap().is_none());
        assert!(begin_batch(std::iter::empty()).unwrap().is_none());
        note_batch_forward([1usize, 1].into_iter()).unwrap();
        assert!(note_batch_forward(std::iter::empty()).is_ok());
    }

    #[test]
    fn the_section_line_names_every_field_in_order_and_adds_up() {
        // Eight forwards staged 1650 ms inside a 4200 ms section, so the
        // unaccounted remainder is 2550 ms; the three setup spans and the
        // epilogue are parts of those two numbers, never extra terms.
        let line = PrefillSectionLine::account(
            SECTION_ENTRY_DS_EP_CLI,
            [120_000_000, 300_000_000, 4_000_000],
            [300_000_000, 150_000_000],
            [0; N_TAIL_SPLIT],
            1_650_000_000,
            500_000_000,
            4_200_000_000,
            8,
        );
        assert_eq!(line.gap_ns(), 2_550_000_000);
        // The epilogue split is nested in epilogue_ms, not an extra term.
        assert_eq!(line.head_ns() + line.tail_ns() + line.drain_ns(), line.epilogue_ns);
        assert_eq!(line.head_ns(), 300_000_000);
        assert_eq!(line.drain_ns(), 150_000_000);
        assert_eq!(line.tail_ns(), 50_000_000);
        // Additivity: the section is exactly the staged forwards plus the gap.
        assert_eq!(line.forwards_ns + line.gap_ns(), line.section_total_ns);
        // Nesting: the KV and weight setup spans run inside the forwards, the
        // prompt load and the epilogue inside the gap.
        assert_eq!(line.nested_setup_ns(), 420_000_000);
        assert!(line.forwards_ns >= line.nested_setup_ns());
        assert!(line.gap_ns() >= line.setup_ns[SETUP_PROMPT] + line.epilogue_ns);
        let text = line.line();
        assert!(
            text.starts_with(
                "ds: PREFLOW_SECTION entry=ig-ep-cli:run_dp_batch_n:prefill_t0 \
                 setup_kv_ms=120.000 setup_weights_ms=300.000 setup_prompt_ms=4.000 \
                 forwards_ms=1650.000 epilogue_ms=500.000 section_total_ms=4200.000 \
                 gap_ms=2550.000 forwards=8 "
            ),
            "{text}"
        );
        // The two groups are greppable independently: the section tag is not a
        // prefix/extension of the per-forward tag, and the note says how the
        // gap is obtained.
        assert!(!PREFILL_SECTION_LINE.contains(PREFILL_STAGE_LINE), "{text}");
        assert!(!PREFILL_STAGE_LINE.contains(PREFILL_SECTION_LINE), "{text}");
        assert!(!text.contains("PREFLOW_STAGE"), "{text}");
        assert!(text.contains("computed at print time"), "{text}");
        assert!(text.contains("never stored"), "{text}");
        // The setup order on the line is the SETUP_NAMES order.
        assert_eq!(SETUP_NAMES, ["kv", "weights", "prompt"]);
        let (kv, rest) = text.split_once("setup_kv_ms=").expect("kv field");
        assert!(kv.ends_with("PREFLOW_SECTION entry=ig-ep-cli:run_dp_batch_n:prefill_t0 "));
        assert!(rest.contains("setup_weights_ms="), "{text}");
        assert!(rest.find("setup_weights_ms=") < rest.find("setup_prompt_ms="), "{text}");
        // The epilogue split is appended after the sample count, in the
        // AUX_NAMES order, so the fields the first lease read stay untouched
        // and an existing parser/grep still matches them.
        assert_eq!(AUX_NAMES, ["head", "drain"]);
        let split = text
            .split_once("forwards=8 head_ms=300.000 tail_ms=50.000 drain_ms=150.000 seam_ms=")
            .expect("head/tail/drain/seam fields in AUX order after forwards=");
        assert!(split.1.starts_with("2046.000 "), "{text}");
        assert!(!text.contains("tail_ns="), "the tail has no stored field");
        // The tail split is appended after seam_ms, in TAIL_SPLIT_NAMES order;
        // with no measured tail parts the residual is the whole 50 ms tail.
        assert_eq!(TAIL_SPLIT_NAMES, ["close", "logits", "end"]);
        assert!(
            text.contains(
                "seam_ms=2046.000 close_ms=0.000 logits_ms=0.000 end_ms=0.000 tail_rest_ms=50.000 "
            ),
            "{text}"
        );
        assert!(!text.contains("tail_rest_ns="), "the tail rest has no stored field");
        assert_eq!(line.tail_rest_ns(), line.tail_ns());
        // This synthetic section carries ~2 s of driver seam by construction
        // (setup_prompt + epilogue are far below gap), so the tolerance check
        // is the negative case: it must flag, not pass, a seam that large.
        assert_eq!(line.seam_ns(), 2_046_000_000);
        assert!(!line.additivity_within_tolerance(), "{text}");
    }

    #[test]
    fn the_gap_is_computed_from_the_parts_not_stored() {
        // The same section total with two different forwards sums: the gap
        // follows the parts (the value has no field to set), and a forwards
        // sum above the total saturates instead of wrapping.
        let a = PrefillSectionLine::account(
            "e",
            [0; N_SETUP],
            [0; N_AUX],
            [0; N_TAIL_SPLIT],
            1_000_000_000,
            0,
            4_000_000_000,
            8,
        );
        let b = PrefillSectionLine::account(
            "e",
            [0; N_SETUP],
            [0; N_AUX],
            [0; N_TAIL_SPLIT],
            3_000_000_000,
            0,
            4_000_000_000,
            8,
        );
        let c = PrefillSectionLine::account(
            "e",
            [0; N_SETUP],
            [0; N_AUX],
            [0; N_TAIL_SPLIT],
            5_000_000_000,
            0,
            4_000_000_000,
            8,
        );
        assert_eq!(a.gap_ns(), 3_000_000_000);
        assert_eq!(b.gap_ns(), 1_000_000_000);
        assert_eq!(c.gap_ns(), 0);
        assert!(a.line().contains("gap_ms=3000.000"), "{}", a.line());
        assert!(b.line().contains("gap_ms=1000.000"), "{}", b.line());
        assert!(!a.line().contains("gap_ns="), "the gap has no stored field");
        // An empty section prints zeros, not a division error.
        let empty = PrefillSectionLine::default();
        assert_eq!(empty.gap_ns(), 0);
        assert!(empty.line().contains("gap_ms=0.000"), "{}", empty.line());
    }

    #[test]
    fn the_epilogue_splits_into_head_tail_and_drain() {
        // head 900 + drain 400 measured inside a 1400 ms epilogue: the tail is
        // the printed residual (100), so the three parts close the epilogue
        // instead of being an extra term of the section.
        let line = PrefillSectionLine::account(
            "e",
            [0; N_SETUP],
            [900_000_000, 400_000_000],
            [0; N_TAIL_SPLIT],
            0,
            1_400_000_000,
            1_400_000_000,
            1,
        );
        assert_eq!(line.head_ns(), 900_000_000);
        assert_eq!(line.drain_ns(), 400_000_000);
        assert_eq!(line.tail_ns(), 100_000_000);
        assert_eq!(line.head_ns() + line.tail_ns() + line.drain_ns(), line.epilogue_ns);
        // No tail parts were measured here, so the residual carries the tail.
        assert_eq!(line.measured_tail_ns(), 0);
        assert_eq!(line.tail_rest_ns(), 100_000_000);
        // Two independent host brackets can never overlap in a real run, but a
        // synthetic value must still saturate instead of wrapping: the tail is
        // zero and the measured spans keep their own sums.
        let hot = PrefillSectionLine::account(
            "e",
            [0; N_SETUP],
            [2_000_000_000, 2_000_000_000],
            [0; N_TAIL_SPLIT],
            0,
            1_000_000_000,
            1_000_000_000,
            1,
        );
        assert_eq!(hot.tail_ns(), 0);
        assert_eq!(hot.head_ns(), 2_000_000_000);
        assert_eq!(hot.drain_ns(), 2_000_000_000);
        // An empty section prints zeros, not a division by zero.
        let empty = PrefillSectionLine::default();
        assert_eq!(empty.head_ns() + empty.tail_ns() + empty.drain_ns(), 0);
        assert!(empty
            .line()
            .contains(
                "head_ms=0.000 tail_ms=0.000 drain_ms=0.000 seam_ms=0.000 close_ms=0.000 logits_ms=0.000 end_ms=0.000 tail_rest_ms=0.000"
            ));
        assert!(empty.additivity_within_tolerance());
    }

    #[test]
    fn the_tail_split_names_the_parts_in_order_and_adds_up() {
        // head 900 + drain 400 + tail 1000 of a 2300 ms epilogue, with the tail
        // split close 300 + logits 40 + end 60 and 600 ms left as tail_rest.
        let line = PrefillSectionLine::account(
            "e",
            [0; N_SETUP],
            [900_000_000, 400_000_000],
            [300_000_000, 40_000_000, 60_000_000],
            0,
            2_300_000_000,
            2_300_000_000,
            1,
        );
        assert_eq!(line.tail_ns(), 1_000_000_000);
        assert_eq!(line.close_ns(), 300_000_000);
        assert_eq!(line.logits_ns(), 40_000_000);
        assert_eq!(line.end_ns(), 60_000_000);
        assert_eq!(line.measured_tail_ns(), 400_000_000);
        assert_eq!(line.tail_rest_ns(), 600_000_000);
        assert_eq!(
            line.close_ns() + line.logits_ns() + line.end_ns() + line.tail_rest_ns(),
            line.tail_ns(),
            "the tail split must close the old tail by construction"
        );
        // The new parts are nested in tail_ns, so the old section identity and
        // accounted_ns() are unchanged (the parts are not extra section terms).
        assert_eq!(line.head_ns() + line.tail_ns() + line.drain_ns(), line.epilogue_ns);
        assert_eq!(line.accounted_ns(), 2_300_000_000);
        // The old fields keep their bytes and order; the tail split is appended
        // after seam_ms in TAIL_SPLIT_NAMES order.
        assert_eq!(TAIL_SPLIT_NAMES, ["close", "logits", "end"]);
        let text = line.line();
        assert!(
            text.starts_with(
                "ds: PREFLOW_SECTION entry=e setup_kv_ms=0.000 setup_weights_ms=0.000 setup_prompt_ms=0.000 forwards_ms=0.000 epilogue_ms=2300.000 section_total_ms=2300.000 gap_ms=2300.000 forwards=1 head_ms=900.000 tail_ms=1000.000 drain_ms=400.000 seam_ms=0.000 close_ms=300.000 logits_ms=40.000 end_ms=60.000 tail_rest_ms=600.000 "
            ),
            "{text}"
        );
        // The three parts are nested in tail_ms, so a part sum above the tail
        // saturates the residual instead of wrapping it (the same synthetic
        // outlier rule as tail/seam).
        let hot = PrefillSectionLine::account(
            "e",
            [0; N_SETUP],
            [0, 0],
            [800_000_000, 800_000_000, 800_000_000],
            0,
            100_000_000,
            100_000_000,
            1,
        );
        assert_eq!(hot.tail_rest_ns(), 0);
        assert_eq!(hot.measured_tail_ns(), 2_400_000_000);
        // An empty line still prints every tail part as zero.
        let empty = PrefillSectionLine::default();
        assert_eq!(empty.measured_tail_ns(), 0);
        assert_eq!(empty.tail_rest_ns(), 0);
        assert!(empty.line().contains("close_ms=0.000 logits_ms=0.000 end_ms=0.000 tail_rest_ms=0.000"), "{}", empty.line());
    }

    #[test]
    fn the_epilogue_split_closes_the_section_within_the_documented_tolerance() {
        // Rep 1 of a measured run, in nanoseconds: forwards
        // 1498.0, setup_prompt 0.02, epilogue 2306.5 (head 1900 + tail 6.5 +
        // drain 400) of a 3801.8 ms section. The named parts plus the seam must
        // close section_total within the documented 1 percent.
        let rep1 = PrefillSectionLine::account(
            SECTION_ENTRY_DS_EP_CLI,
            [8_400_000, 0, 20_000],
            [1_900_000_000, 400_000_000],
            [0; N_TAIL_SPLIT],
            1_498_000_000,
            2_306_500_000,
            3_801_800_000,
            8,
        );
        assert_eq!(rep1.head_ns() + rep1.tail_ns() + rep1.drain_ns(), rep1.epilogue_ns);
        assert_eq!(rep1.tail_ns(), 6_500_000);
        assert_eq!(rep1.accounted_ns(), 1_498_020_000 + 2_306_500_000);
        // The host-measured epilogue is 2.7 ms larger than the gap the
        // stream-time forwards leave, so the printed seam saturates at zero and
        // the part sum sits 2.7 ms above the section total: 0.07 percent, well
        // inside the documented tolerance.
        assert_eq!(rep1.seam_ns(), 0);
        assert!(rep1.accounted_ns() > rep1.section_total_ns);
        // Rep 3 of the same lease repeats that shape 7x larger (drain 4731.7 of
        // a 6305.3 ms section), which is the point of the split: the head and
        // the drain, not the forwards, are the variance.
        let rep3 = PrefillSectionLine::account(
            SECTION_ENTRY_DS_EP_CLI,
            [8_400_000, 0, 20_000],
            [4_000_000_000, 700_000_000],
            [0; N_TAIL_SPLIT],
            1_576_000_000,
            4_731_700_000,
            6_305_300_000,
            8,
        );
        assert_eq!(rep3.head_ns() + rep3.tail_ns() + rep3.drain_ns(), rep3.epilogue_ns);
        assert_eq!(rep3.seam_ns(), 0);
        assert!(rep3.additivity_within_tolerance());
        // A clean section has a positive seam (the driver's argmax/retrieval
        // and print overhead, 7 ms here) and closes exactly: the printed
        // seam_ms is that remainder, not a cached field.
        let clean = PrefillSectionLine::account(
            SECTION_ENTRY_DS_EP_CLI,
            [8_400_000, 0, 20_000],
            [300_000_000, 200_000_000],
            [0; N_TAIL_SPLIT],
            1_000_000_000,
            500_000_000,
            1_507_020_000,
            8,
        );
        assert_eq!(clean.tail_ns(), 0);
        assert_eq!(clean.seam_ns(), 7_000_000);
        assert!(clean.line().contains("seam_ms=7.000"), "{}", clean.line());
        assert!(clean.additivity_within_tolerance());
        // Both lease reps pass; a section whose named parts miss the total by
        // more than one percent does not (genuine instrument drift).
        assert!(rep1.additivity_within_tolerance());
        assert!(rep3.additivity_within_tolerance());
        let drift = PrefillSectionLine::account(
            "e",
            [0; N_SETUP],
            [200_000_000, 100_000_000],
            [0; N_TAIL_SPLIT],
            1_000_000_000,
            300_000_000,
            2_000_000_000,
            8,
        );
        assert!(!drift.additivity_within_tolerance(), "{}", drift.line());
    }

    #[test]
    fn the_section_folds_the_head_and_drain_spans_and_stays_additive_at_close() {
        // Seed an open section, take one head span and one drain span (their
        // real brackets live in batch_head_tail and around the two
        // ig_kernels::sync() calls), fold one forward with a 9 ms post-mark
        // tail, close.
        let t0 = std::time::Instant::now() - std::time::Duration::from_millis(30);
        test_open_section(SECTION_ENTRY_DS_EP_CLI, t0);
        section_lap_aux(AUX_HEAD, Some(std::time::Instant::now() - std::time::Duration::from_millis(2)));
        section_lap_aux(AUX_DRAIN, Some(std::time::Instant::now() - std::time::Duration::from_millis(3)));
        // An out-of-range tag is a no-op, never a panic, and a closed/absent
        // section accumulates nothing even with a live stamp.
        section_lap_aux(N_AUX, Some(std::time::Instant::now()));
        let step = PrefillStageStep::account(1, [0; N_NAMED], 5_000_000, 43, 517, 0);
        section_note_forward(&step, 9_000_000, std::time::Instant::now());
        let line = finish_section().expect("an open section prints one line");
        assert!((2_000_000..2_100_000).contains(&line.head_ns()), "{}", line.head_ns());
        assert!((3_000_000..3_100_000).contains(&line.drain_ns()), "{}", line.drain_ns());
        // ~9-2-3 = 4 ms of residual tail (the folded tail plus the close minus
        // the few microseconds each stamp spent between its two reads), and
        // the three parts close the epilogue by construction.
        assert!((3_900_000..4_100_000).contains(&line.tail_ns()), "{}", line.tail_ns());
        assert_eq!(line.head_ns() + line.tail_ns() + line.drain_ns(), line.epilogue_ns);
        // The printed line carries the same split.
        let text = line.line();
        assert!(text.contains("head_ms=2.0"), "{text}");
        assert!(text.contains("drain_ms=3.0"), "{text}");
        assert!(finish_section().is_none(), "a closed section prints nothing more");
    }

    #[test]
    fn the_section_folds_the_tail_parts_and_keeps_the_tail_additive_at_close() {
        // Seed an open section, take one head span, three tail-part spans and
        // one drain span (their real brackets live in batch_head_tail, the two
        // upload/phase_epilogue sites, the first_tok loops and the two
        // ig_kernels::sync() calls), fold one forward with a 20 ms post-mark
        // tail, close.
        let t0 = std::time::Instant::now() - std::time::Duration::from_millis(40);
        test_open_section(SECTION_ENTRY_DS_EP_CLI, t0);
        section_lap_aux(AUX_HEAD, Some(std::time::Instant::now() - std::time::Duration::from_millis(1)));
        section_lap_aux(AUX_DRAIN, Some(std::time::Instant::now() - std::time::Duration::from_millis(2)));
        section_lap_tail(TAIL_CLOSE, Some(std::time::Instant::now() - std::time::Duration::from_millis(3)));
        section_lap_tail(TAIL_LOGITS, Some(std::time::Instant::now() - std::time::Duration::from_millis(4)));
        section_lap_tail(TAIL_END, Some(std::time::Instant::now() - std::time::Duration::from_millis(5)));
        // An out-of-range tail tag is a no-op, never a panic.
        section_lap_tail(N_TAIL_SPLIT, Some(std::time::Instant::now()));
        let step = PrefillStageStep::account(1, [0; N_NAMED], 5_000_000, 43, 517, 0);
        section_note_forward(&step, 20_000_000, std::time::Instant::now());
        let line = finish_section().expect("an open section prints one line");
        assert!((1_000_000..1_100_000).contains(&line.head_ns()), "{}", line.head_ns());
        assert!((2_000_000..2_100_000).contains(&line.drain_ns()), "{}", line.drain_ns());
        assert!((3_000_000..3_100_000).contains(&line.close_ns()), "{}", line.close_ns());
        assert!((4_000_000..4_100_000).contains(&line.logits_ns()), "{}", line.logits_ns());
        assert!((5_000_000..5_100_000).contains(&line.end_ns()), "{}", line.end_ns());
        // The 20 ms folded tail minus head/drain is the old tail; the three
        // measured parts are nested in it and the residual is what is left.
        assert!((16_900_000..17_100_000).contains(&line.tail_ns()), "{}", line.tail_ns());
        assert!(
            (4_800_000..5_100_000).contains(&line.tail_rest_ns()),
            "{}",
            line.tail_rest_ns()
        );
        assert_eq!(
            line.close_ns() + line.logits_ns() + line.end_ns() + line.tail_rest_ns(),
            line.tail_ns()
        );
        assert_eq!(line.head_ns() + line.tail_ns() + line.drain_ns(), line.epilogue_ns);
        // The printed line carries the same split, in order after seam_ms.
        let text = line.line();
        for field in ["close_ms=3.", "logits_ms=4.", "end_ms=5.", "tail_rest_ms="] {
            assert!(text.contains(field), "{field} missing: {text}");
        }
        assert!(text.find("seam_ms=").unwrap() < text.find("close_ms=").unwrap(), "{text}");
        assert!(text.find("close_ms=").unwrap() < text.find("logits_ms=").unwrap(), "{text}");
        assert!(text.find("logits_ms=").unwrap() < text.find("end_ms=").unwrap(), "{text}");
        assert!(text.find("end_ms=").unwrap() < text.find("tail_rest_ms=").unwrap(), "{text}");
        assert!(finish_section().is_none(), "a closed section prints nothing more");
    }

    #[test]
    fn the_section_folds_the_parts_and_computes_the_gap_at_close() {
        // Seed an open section (the switch cannot be armed in the test
        // process), take one setup span, fold one forward, close.
        let t0 = std::time::Instant::now() - std::time::Duration::from_millis(20);
        test_open_section(SECTION_ENTRY_DS_EP_CLI, t0);
        section_lap(SETUP_PROMPT, Some(std::time::Instant::now() - std::time::Duration::from_millis(1)));
        // An out-of-range tag is a no-op, never a panic.
        section_lap(N_SETUP, Some(std::time::Instant::now()));
        let step = PrefillStageStep::account(1, [0; N_NAMED], 5_000_000, 43, 517, 0);
        section_note_forward(&step, 2_000_000, std::time::Instant::now());
        let line = finish_section().expect("an open section prints one line");
        assert_eq!(line.forwards, 1);
        assert_eq!(line.forwards_ns, 5_000_000);
        // The out-of-range tag above accumulated nothing.
        assert!(line.setup_ns[SETUP_PROMPT] >= 1_000_000, "{}", line.setup_ns[SETUP_PROMPT]);
        assert!(line.setup_ns[SETUP_PROMPT] < 1_100_000, "{}", line.setup_ns[SETUP_PROMPT]);
        assert_eq!(line.setup_ns[SETUP_KV], 0);
        assert_eq!(line.setup_ns[SETUP_WEIGHTS], 0);
        // epilogue = the folded post-mark tail plus the close (a few ns).
        assert!(line.epilogue_ns >= 2_000_000, "{}", line.epilogue_ns);
        assert!(line.epilogue_ns < 2_100_000, "{}", line.epilogue_ns);
        // ~20 ms section, 5 ms of it staged: the gap is the rest, and it is
        // the printed field, not a cached one.
        assert!(line.section_total_ns >= 20_000_000, "{}", line.section_total_ns);
        assert_eq!(line.gap_ns(), line.section_total_ns - 5_000_000);
        assert!(!section_active(), "the section must be closed");
        assert!(finish_section().is_none(), "a closed section prints nothing more");
    }

    #[test]
    fn the_disarmed_section_path_records_nothing() {
        // The test process never exports the switch: the section API must be
        // inert -- no scope, no clock read, no accumulated span, no line.
        assert!(!on().unwrap(), "the switch must be off in the test process");
        assert!(!section_active());
        let scope = begin_section(SECTION_ENTRY_DS_EP_CLI).unwrap();
        assert!(scope.is_none(), "a disarmed section must not open");
        assert!(!section_active());
        assert!(section_stamp().is_none());
        for tag in [SETUP_KV, SETUP_WEIGHTS, SETUP_PROMPT] {
            section_lap(tag, None);
        }
        // The epilogue brackets are inert the same way: no stamp is handed out
        // (so the head/drain sites never read a clock) and a lap against no
        // open section accumulates nothing even with a live stamp.
        for tag in [AUX_HEAD, AUX_DRAIN] {
            section_lap_aux(tag, None);
        }
        section_lap_aux(AUX_HEAD, Some(std::time::Instant::now()));
        // The tail-part brackets are inert identically: `section_stamp`
        // already returned None above, and a lap against no open section
        // accumulates nothing even with a live stamp.
        for tag in [TAIL_CLOSE, TAIL_LOGITS, TAIL_END] {
            section_lap_tail(tag, None);
        }
        section_lap_tail(TAIL_CLOSE, Some(std::time::Instant::now()));
        // An out-of-range tail tag with no section is a no-op too.
        section_lap_tail(N_TAIL_SPLIT, Some(std::time::Instant::now()));
        assert!(finish_section().is_none(), "nothing was accumulated to print");
        // A scope that is dropped (the error path) leaves nothing behind.
        drop(scope);
        assert!(finish_section().is_none());
        assert!(!section_active());
    }

    #[test]
    fn the_decode_switch_is_off_by_default_and_refuses_everything_else() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert!(!parse_decode_switch(off).unwrap(), "{off:?} must be off");
        }
        for on in [Some("1"), Some(" 1 ")] {
            assert!(parse_decode_switch(on).unwrap(), "{on:?} must be armed");
        }
        for bad in ["2", "true", "on", "yes", "1.0", "-1", "01"] {
            let e = parse_decode_switch(Some(bad)).expect_err(bad);
            assert!(
                e.starts_with(DECODE_STAGE_REFUSED),
                "{bad}: the refusal must be named, got {e}"
            );
            assert!(
                e.contains("IG_DECODE_STAGE_PROFILE"),
                "{bad}: missing the switch name: {e}"
            );
            assert!(
                !e.contains(PREFILL_STAGE_SWITCH),
                "{bad}: the decode refusal must not name the prefill switch: {e}"
            );
        }
    }

    #[test]
    fn the_decode_line_names_every_field_in_order_and_adds_up() {
        // attn 1, dense 2, expert 3, comb 4, head 5, kv 6 ms of a 25 ms step, so
        // other = 4 ms. The six named stages plus other must equal total.
        let step = DecodeStageStep::account(
            8,
            [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000, 6_000_000],
            25_000_000,
            43,
            476,
            0,
        );
        assert_eq!(step.named_ns(), 21_000_000);
        assert_eq!(step.other_ns, 4_000_000);
        assert_eq!(
            step.named_ns() + step.other_ns,
            step.total_ns,
            "the six named stages plus other must add up to total"
        );
        let line = step.line();
        assert!(
            line.starts_with(
                "ds: DECODE_STAGE step n=8 attn_ms=1.000 dense_ms=2.000 expert_ms=3.000 \
                 comb_ms=4.000 head_ms=5.000 kv_ms=6.000 other_ms=4.000 total_ms=25.000 \
                 layers=43 marks=476 bad=0 "
            ),
            "{line}"
        );
        assert!(line.contains("event-based"), "{line}");
        assert!(line.contains("default off"), "{line}");
        assert!(line.contains("eager-mode only"), "{line}");
        // The tag order on the line is the D_TAG_NAMES order.
        assert_eq!(D_TAG_NAMES, ["attn", "dense", "expert", "comb", "head", "kv", "other"]);
        let mut at = 0usize;
        for name in &D_TAG_NAMES[..N_D_NAMED] {
            let field = format!("{name}_ms=");
            let pos = line.find(&field).unwrap_or_else(|| panic!("{field} missing: {line}"));
            assert!(pos > at, "{field} out of order: {line}");
            at = pos;
        }
        assert!(line.find("other_ms=").unwrap() > at, "{line}");
        assert!(line.find("total_ms=").unwrap() > line.find("other_ms=").unwrap(), "{line}");
    }

    #[test]
    fn the_decode_other_is_the_residual_and_saturates_never_negatively() {
        // A sum of windows above the span (per-window rounding) must not make
        // other wrap: it saturates at zero and the identity still holds against
        // the rounded total.
        let step = DecodeStageStep::account(8, [6, 6, 6, 6, 6, 6], 35, 1, 8, 0);
        assert_eq!(step.other_ns, 0);
        assert_eq!(step.named_ns() + step.other_ns, 36);
        // The empty case prints zeros, not a division error.
        let empty = DecodeStageStep::default();
        assert_eq!(empty.total_ns, 0);
        assert!(empty.line().contains("total_ms=0.000"));
    }

    #[test]
    fn the_decode_run_accumulator_is_a_mean_per_step_with_the_spread() {
        let mut acc = DecodeStageAcc::default();
        assert_eq!(acc.steps, 0);
        assert_eq!(acc.mean_ms(), [0.0; N_D_NAMED + 2]);
        // Two steps, 1..6 ms named and 7 ms residual of a 28/30 ms step each.
        for total in [28_000_000u64, 30_000_000u64] {
            acc.add(&DecodeStageStep::account(
                8,
                [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000, 6_000_000],
                total,
                43,
                476,
                0,
            ));
        }
        assert_eq!(acc.steps, 2);
        assert_eq!(acc.n_min, 8);
        assert_eq!(acc.n_max, 8);
        assert_eq!(acc.layers, 86);
        assert_eq!(acc.marks, 952);
        assert_eq!(acc.total_min_ns, 28_000_000);
        assert_eq!(acc.total_max_ns, 30_000_000);
        // The residual is the mean of the two steps' residuals: 7 and 9 ms.
        assert_eq!(acc.mean_ms(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 29.0]);
        let line = acc.summary_line();
        assert!(
            line.starts_with(
                "ds: DECODE_STAGE steps=2 n_min=8 n_max=8 attn_ms=1.000 dense_ms=2.000 \
                 expert_ms=3.000 comb_ms=4.000 head_ms=5.000 kv_ms=6.000 other_ms=8.000 \
                 total_ms=29.000 layers_per_step=43.00 marks_per_step=476.0 bad=0 \
                 total_min_ms=28.000 total_max_ms=30.000 "
            ),
            "{line}"
        );
        // The aggregate is additive the same way a single step is.
        let sum: f64 = acc.mean_ms().iter().sum();
        assert!((sum - 2.0 * 29.0).abs() < 1e-9, "{sum}");
        // A flush with nothing measured prints nothing and resets nothing.
        decode_flush_summary();
        assert_eq!(acc.steps, 2);
    }

    #[test]
    fn the_decode_disarmed_path_records_nothing() {
        // The test process never exports the switch; the latch is off and the
        // whole decode API must be inert: no recorder, no event, no query, no
        // allocation.
        assert!(!decode_on().unwrap(), "the switch must be off in the test process");
        let before = decode_recorded_marks();
        let scope = decode_begin_step(8).unwrap();
        assert!(scope.is_none(), "a disarmed step must not open a recorder");
        for tag in 0..N_D_TAGS {
            decode_mark(tag);
        }
        decode_note_layer();
        decode_refuse_lane("graph_lane", "where=test");
        assert_eq!(decode_recorded_marks(), before);
        assert!(!decode_active());
        // The run flush is just as inert (it prints nothing and resets nothing).
        decode_flush_summary();
        assert!(!decode_active());
    }

    #[test]
    fn the_ep_split_names_the_parts_in_order_and_closes_the_cycle() {
        // plan 2 + expert 3 ms of a 21 ms forward whose other reads 6 ms, and an
        // ep window of 6 ms. The four host-wall parts are windows INSIDE that
        // window: 1 + 2 + 1 + 1.5 ms, leaving 0.5 ms of unbracketed seam.
        let named = [2_000_000, 3_000_000, 1_000_000, 4_000_000, 5_000_000];
        let step = PrefillStageStep::account(8, named, 21_000_000, 43, 486, 0)
            .with_parts([0, 6_000_000, 0])
            .with_ep_parts([1_000_000, 2_000_000, 1_000_000, 1_500_000]);
        assert_eq!(step.ep_ns(), 6_000_000, "ep keeps its pre-split reading");
        assert_eq!(step.ep_cycle_ns(), 11_000_000, "cycle = ep + plan + expert");
        assert_eq!(step.ep_parts_sum_ns(), 5_500_000);
        assert_eq!(step.ep_rem_ns(), 500_000);
        assert!(step.ep_closes(), "the four parts plus the residual close ep");
        // The six-part tiling the line documents: the four measured parts, the
        // chain (plan + expert, no field of its own) and the residual.
        assert_eq!(
            step.ep_parts_sum_ns()
                + step.stage_ns[ST_PLAN]
                + step.stage_ns[ST_EXPERT]
                + step.ep_rem_ns(),
            step.ep_cycle_ns()
        );
        // The wait pair and the preregistered gate: 3.5 of 6 ms is over half.
        assert_eq!(step.ep_wait_ns(), 3_500_000);
        assert!(step.ep_wait_dominates());
        // Field order on the line: appended after pfp_rem_ms, parent first, then
        // the four parts in EP_PART_NAMES order, then the computed residual.
        assert_eq!(
            EP_PART_NAMES,
            ["disp_issue", "disp_wait", "comb_issue", "comb_wait"]
        );
        let line = step.line();
        assert!(
            line.contains(
                "pfp_rem_ms=0.000 ep_cycle_ms=11.000 ep_disp_issue_ms=1.000 \
                 ep_disp_wait_ms=2.000 ep_comb_issue_ms=1.000 ep_comb_wait_ms=1.500 \
                 ep_rem_ms=0.500 "
            ),
            "{line}"
        );
        let pos = |k: &str| line.find(k).unwrap_or_else(|| panic!("{k} missing: {line}"));
        for pair in [
            ("pfp_rem_ms=", "ep_cycle_ms="),
            ("ep_cycle_ms=", "ep_disp_issue_ms="),
            ("ep_disp_issue_ms=", "ep_disp_wait_ms="),
            ("ep_disp_wait_ms=", "ep_comb_issue_ms="),
            ("ep_comb_issue_ms=", "ep_comb_wait_ms="),
            ("ep_comb_wait_ms=", "ep_rem_ms="),
        ] {
            assert!(
                pos(pair.0) < pos(pair.1),
                "{} must precede {}: {line}",
                pair.0,
                pair.1
            );
        }
        // A step that never saw a bracket keeps zeros and the residual is the
        // whole window, so the line's shape is lane-independent.
        let plain = PrefillStageStep::account(8, named, 21_000_000, 43, 486, 0)
            .with_parts([0, 6_000_000, 0]);
        assert_eq!(plain.ep_parts_ns, [0; N_EP_PARTS]);
        assert_eq!(plain.ep_rem_ns(), plain.ep_ns());
        assert_eq!(plain.ep_wait_ns(), 0);
        assert!(
            !plain.ep_wait_dominates(),
            "a reading without brackets is not a verdict"
        );
        assert!(plain.ep_closes());
        // A partially bracketed window leaves the rest in the residual instead of
        // re-labelling it.
        let partial = plain.with_ep_parts([500_000, 0, 0, 0]);
        assert_eq!(partial.ep_parts_sum_ns(), 500_000);
        assert_eq!(partial.ep_rem_ns(), 5_500_000);
        assert!(partial.ep_closes());
        // The run aggregate carries the same block: the lease reads the summary
        // line, so its shape is pinned here too.
        let mut acc = PrefillStageAcc::default();
        assert_eq!(acc.ep_parts_mean_ms(), [0.0; N_EP_PARTS + 1]);
        assert_eq!(acc.ep_cycle_mean_ms(), 0.0);
        acc.add(&step);
        assert_eq!(acc.ep_parts_ns, [1_000_000, 2_000_000, 1_000_000, 1_500_000]);
        assert_eq!(acc.ep_parts_mean_ms(), [1.0, 2.0, 1.0, 1.5, 0.5]);
        assert_eq!(acc.ep_cycle_mean_ms(), 11.0);
        let summary = acc.summary_line();
        assert!(
            summary.contains(
                "pfp_rem_ms=0.000 ep_cycle_ms=11.000 ep_disp_issue_ms=1.000 \
                 ep_disp_wait_ms=2.000 ep_comb_issue_ms=1.000 ep_comb_wait_ms=1.500 \
                 ep_rem_ms=0.500 pgt_grow_ms=0.000 pgt_prep_ms=0.000 pgt_sl_bt_ms=0.000 \
                 pgt_dense_bt_ms=0.000 pgt_rem_ms=0.000 ffn_hc_ms=0.000 ffn_norm_ms=0.000 \
                 ffn_router_ms=0.000 ffn_route_ms=0.000 ffn_shexp_ms=0.000 ffn_rem_ms=0.000 \
                 (mean per prefill forward"
            ),
            "{summary}"
        );
    }

    #[test]
    fn the_ep_residual_split_names_nine_windows_and_closes_on_synthetic_numbers() {
        // Pure arithmetic, no device: a hand-made tiling of a 6 ms ep window with
        // 1.9 ms of host brackets inside it, so sum(device) - brackets ==
        // ep_rem == 4.1 ms and both closure checks read zero.
        assert_eq!(EP_WINDOW_NAMES.len(), N_EP_WINDOWS);
        assert_eq!(N_EP_WINDOWS, 9);
        assert_eq!(EP_WINDOW_NAMES[EPW_A_ENTRY], "a_entry");
        assert_eq!(EP_WINDOW_NAMES[EPW_CTRL], "ctrl");
        assert_eq!(EP_WINDOW_NAMES[EPW_DISP_ISSUE], "disp_issue");
        assert_eq!(EP_WINDOW_NAMES[EPW_DISP_WAIT], "disp_wait");
        assert_eq!(EP_WINDOW_NAMES[EPW_A_TAIL], "a_tail");
        assert_eq!(EP_WINDOW_NAMES[EPW_B_LEAD], "b_lead");
        assert_eq!(EP_WINDOW_NAMES[EPW_COMB_ISSUE], "comb_issue");
        assert_eq!(EP_WINDOW_NAMES[EPW_COMB_WAIT], "comb_wait");
        assert_eq!(EP_WINDOW_NAMES[EPW_B_TAIL], "b_tail");
        let w = [
            500_000, 1_000, 1_200_000, 300_000, 400_000, 200_000, 600_000, 2_500_000, 299_000,
        ];
        let host = [1_000_000, 200_000, 400_000, 300_000];
        let text = ep_window_text(&w, &host, 6_000_000, 4_100_000, 387, 0, 43, false);
        assert!(
            text.contains(
                "PREFLOW_EP_WINDOW forwards=1 warm=0 layers=43 marks=387 refused=0"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "names=a_entry,ctrl,disp_issue,disp_wait,a_tail,b_lead,comb_issue,comb_wait,b_tail"
            ),
            "{text}"
        );
        assert!(text.contains("sum_dev_ms=6.000000"), "{text}");
        assert!(text.contains("brackets_ms=1.900000"), "{text}");
        assert!(
            text.contains("tile_ms=0.000000"),
            "the nine windows tile ep exactly: {text}"
        );
        assert!(
            text.contains("rem_ms=0.000000"),
            "the split closes against ep_rem: {text}"
        );
        assert!(text.contains("host_comb_wait_ms=0.300000"), "{text}");
        // A forward whose marks did not tile (no windows recorded, three marks
        // refused) is REPORTED, never absorbed: tile_ms and rem_ms are negative
        // and the control/mark counts say so.
        let empty = [0u64; N_EP_WINDOWS];
        let text2 = ep_window_text(&empty, &host, 6_000_000, 4_100_000, 0, 3, 43, true);
        assert!(text2.contains("tile_ms=-6.000000"), "{text2}");
        assert!(text2.contains("rem_ms=-6.000000"), "{text2}");
        assert!(text2.contains("refused=3"), "{text2}");
        assert!(text2.contains("warm=1"), "{text2}");
    }

    #[test]
    fn the_ep_residual_split_admits_its_openers_and_nothing_else() {
        // The two opener marks are the calls that OPEN the ST_EP window, so they
        // admit even when no window is open; every other mark admits only inside
        // an open ST_EP window. This is the rule whose absence made the first
        // measurement attempt read marks=0 / refused=344 / ep_ms=0.000.
        assert!(ep_mark_admitted(true, None));
        assert!(ep_mark_admitted(true, Some(ST_LTAIL as u8)));
        assert!(ep_mark_admitted(false, Some(ST_EP as u8)));
        assert!(!ep_mark_admitted(false, None));
        assert!(!ep_mark_admitted(false, Some(ST_PLAN as u8)));
        assert!(!ep_mark_admitted(false, Some(ST_LTAIL as u8)));
    }

    #[test]
    fn the_ep_residual_split_is_inert_while_unarmed() {
        // Default off: no recorder, no event, no clock read. The counters the
        // module already keeps for this purpose must not move.
        let before = recorded_marks();
        mark_ep_window(EPW_CTRL);
        mark_ep_window(EPW_DISP_WAIT);
        mark_ep_window(N_EP_WINDOWS);
        mark_ep_hold(EPW_A_ENTRY);
        assert_eq!(
            recorded_marks(),
            before,
            "unarmed ep-window marks must create no event"
        );
        assert!(!active(), "unarmed ep-window marks must not install a recorder");
        assert!(
            !ep_windows_on(),
            "the sub-switch is off unless IG_PREFILL_EP_WINDOWS is 1"
        );
        assert_eq!(PREFILL_EP_WINDOW_SWITCH, "IG_PREFILL_EP_WINDOWS");
        assert!(PREFILL_EP_WINDOW_LINE.starts_with("PREFLOW_EP_WINDOW"));
    }

    #[test]
    fn the_kv_rest_split_names_three_windows_and_closes_on_synthetic_numbers() {
        // Pure arithmetic, no device. Rig v2: ONE bracket per layer (43), the
        // tiling of one 54.195 ms kv residual -- 0.001 ms of negative control,
        // 1.5 ms of host bookkeeping and 52.694 ms of indexer tail. The tail
        // windows all carry launches (43 of 43 labelled), and the two counters
        // are separate on purpose: 168 launches (the unarmed arm) against 5376
        // emits (both arms) says the shape changed and the work did not.
        assert_eq!(KV_WINDOW_NAMES.len(), N_KV_WINDOWS);
        assert_eq!(N_KV_WINDOWS, 3);
        assert_eq!(KV_WINDOW_NAMES[KVW_CTRL], "ctrl");
        assert_eq!(KV_WINDOW_NAMES[KVW_PRE], "pre");
        assert_eq!(KV_WINDOW_NAMES[KVW_IDX], "idx_tail");
        let w = [1_000u64, 1_500_000, 52_694_000];
        let n = [43u32, 43, 43];
        let launch = [0u64, 0, 52_200_000];
        let launch_win_n = [0u32, 0, 43];
        let host = [1_000u64, 1_200_000, 52_100_000];
        let text = kv_window_text(
            &w,
            &n,
            &launch,
            &launch_win_n,
            168,
            5_376,
            &host,
            54_195_000,
            86,
            0,
            43,
            false,
        );
        assert!(
            text.starts_with(
                "ds: PREFLOW_KV_WINDOW forwards=1 warm=0 layers=43 marks=86 refused=0 \
                 names=ctrl,pre,idx_tail "
            ),
            "{text}"
        );
        assert!(text.contains("ctrl_ms=0.001000 ctrl_n=43"), "{text}");
        assert!(text.contains("pre_ms=1.500000 pre_n=43"), "{text}");
        assert!(text.contains("idx_tail_ms=52.694000 idx_tail_n=43"), "{text}");
        assert!(
            text.contains("idx_launch_ms=52.200000 idx_launch_n=168 idx_emit_n=5376"),
            "{text}"
        );
        assert!(text.contains("idx_idle_ms=0.494000 idx_idle_n=0"), "{text}");
        assert!(
            text.contains("sum_dev_ms=54.195000 kv_rest_ms=54.195000 rem_ms=0.000000"),
            "the three windows tile the residual exactly: {text}"
        );
        assert!(text.contains("host_idx_tail_ms=52.100000"), "{text}");
        assert!(text.contains("brackets_ms=53.301000"), "{text}");
        // The per-layer arm: 21 launches into the same 43 windows, the same
        // emit count -- the shape moved and the work did not.
        let armed = kv_window_text(
            &[900, 1_400_000, 6_800_000],
            &[43, 43, 43],
            &[0, 0, 6_400_000],
            &[0, 0, 43],
            21,
            5_376,
            &[900, 1_100_000, 6_300_000],
            8_400_000,
            86,
            0,
            43,
            false,
        );
        assert!(
            armed.contains("idx_launch_ms=6.400000 idx_launch_n=21 idx_emit_n=5376"),
            "{armed}"
        );
        // A forward whose marks did not tile is REPORTED, never absorbed: the
        // residue above the residual reads NEGATIVE, not a reassuring zero.
        let short = kv_window_text(
            &w,
            &n,
            &launch,
            &launch_win_n,
            168,
            5_376,
            &host,
            54_000_000,
            86,
            3,
            43,
            true,
        );
        assert!(short.contains("rem_ms=-0.195000"), "{short}");
        assert!(short.contains("warm=1"), "{short}");
        assert!(short.contains("refused=3"), "{short}");
        // Windows far above the residual (a stray call site that stole a
        // sibling's time) read negative by the whole excess.
        let over = kv_window_text(
            &[0, 0, 60_000_000],
            &[0, 0, 43],
            &[0, 0, 0],
            &[0, 0, 0],
            168,
            5_376,
            &[0, 0, 0],
            54_195_000,
            344,
            0,
            43,
            false,
        );
        assert!(over.contains("rem_ms=-5.805000"), "{over}");
        // Saturation lives in the residual itself, never in this line: parts
        // above kv report kv_rest_ms=0 there and a negative residue here.
        let hot = PrefillStageStep::account(1, [0; N_NAMED], 10, 1, 3, 0)
            .with_kv_parts([60_000, 60_000, 60_000]);
        assert_eq!(hot.kv_rest_ns(), 0, "the residual saturates, never wraps");
        assert!(!hot.kv_closes(), "parts above kv must fail the closure");
    }

    #[test]
    fn the_kv_rest_split_is_inert_while_unarmed() {
        // Default off: every call site is two cached bool loads and a return, so
        // no event, no clock read, no allocation, and no recorder is installed.
        let before = recorded_marks();
        assert!(
            !kv_windows_on(),
            "the sub-switch is off unless IG_PREFILL_KV_WINDOWS is 1"
        );
        assert_eq!(PREFILL_KV_WINDOW_SWITCH, "IG_PREFILL_KV_WINDOWS");
        assert!(PREFILL_KV_WINDOW_LINE.starts_with("PREFLOW_KV_WINDOW"));
        assert!(PREFILL_KV_WINDOW_ARMED_LINE.starts_with("PREFLOW_KV_WINDOW_ARMED"));
        mark_kvw(KVW_PRE);
        mark_kvw(KVW_IDX);
        mark_kvw(N_KV_WINDOWS);
        mark_kv_hold(KVW_CTRL);
        note_kvw_launch();
        kv_lap(KVW_CTRL, None, None);
        assert_eq!(
            recorded_marks(),
            before,
            "unarmed kv-window marks must create no event"
        );
        assert!(
            kv_stamp().is_none(),
            "unarmed kv-window brackets must read no clock"
        );
        assert!(!active(), "unarmed kv-window marks must not install a recorder");
        assert_eq!(test_kv_host(), [0; N_KV_WINDOWS]);
    }

    #[test]
    fn the_kv_rest_split_admits_only_inside_the_kv_window_and_labels_one_window() {
        // The hold mark is the call that OPENS the ST_KV window, so it admits
        // unconditionally; every other mark admits only while that window is the
        // one already open.
        assert!(kv_mark_admitted(true, None));
        assert!(kv_mark_admitted(true, Some(ST_ATTN as u8)));
        assert!(kv_mark_admitted(false, Some(ST_KV as u8)));
        assert!(!kv_mark_admitted(false, None));
        assert!(!kv_mark_admitted(false, Some(ST_ATTN as u8)));
        assert!(!kv_mark_admitted(false, Some(ST_SEAM as u8)));
        // Only the window named idx_tail may be labelled as carrying the launch;
        // a sibling is never relabelled, and an empty marker list is a no-op.
        assert_eq!(test_kv_label(KVW_IDX as u8), Some(true));
        assert_eq!(test_kv_label(KVW_PRE as u8), Some(false));
        assert_eq!(test_kv_label(KVW_CTRL as u8), Some(false));
        let mut empty = Recorder::new(1, false);
        kvw_label_launch(&mut empty);
        assert!(empty.kvw_marks.is_empty());
        // A host-only lap on a seeded recorder: the three brackets accumulate
        // independently, and a None stamp or an out-of-range part is a no-op.
        test_install_recorder(8);
        let now = std::time::Instant::now();
        for _ in 0..2 {
            kv_lap(
                KVW_PRE,
                Some(now - std::time::Duration::from_micros(50)),
                Some(now),
            );
        }
        kv_lap(
            KVW_IDX,
            Some(now - std::time::Duration::from_micros(20)),
            Some(now),
        );
        kv_lap(KVW_CTRL, None, Some(now));
        kv_lap(N_KV_WINDOWS, Some(now), Some(now));
        let host = test_kv_host();
        assert!(
            (99_000..=101_000).contains(&host[KVW_PRE]),
            "two 50 us laps: {host:?}"
        );
        assert!(
            (19_000..=21_000).contains(&host[KVW_IDX]),
            "one 20 us lap: {host:?}"
        );
        assert_eq!(host[KVW_CTRL], 0);
    }

    #[test]
    fn the_ep_split_is_a_host_wall_classification_and_moves_no_existing_field() {
        // The brackets are host walls inside a window the ep tag already owns, so
        // ep, plan, expert, the other parts, other and total must be the SAME
        // values with and without them, and the line up to the ep block must be
        // byte-identical.
        let named = [2_000_000, 3_000_000, 1_000_000, 4_000_000, 5_000_000];
        let plain =
            PrefillStageStep::account(8, named, 21_000_000, 43, 486, 0).with_parts([0, 6_000_000, 0]);
        let split = plain.with_ep_parts([1_000_000, 2_000_000, 1_000_000, 1_500_000]);
        assert_eq!(split.stage_ns, plain.stage_ns, "no named stage may move");
        assert_eq!(
            split.parts_ns, plain.parts_ns,
            "ep_ms keeps its exact window set"
        );
        assert_eq!(split.other_ns, plain.other_ns);
        assert_eq!(split.total_ns, plain.total_ns);
        assert_eq!(split.ep_ns(), plain.ep_ns());
        assert_eq!(split.ep_cycle_ns(), plain.ep_cycle_ns());
        assert!(split.other_closes() && split.rest_closes() && split.kv_closes());
        let prefix = |s: &str| {
            s.split("ep_cycle_ms=")
                .next()
                .unwrap_or_default()
                .to_string()
        };
        assert_eq!(prefix(&split.line()), prefix(&plain.line()));
        // The parent field is computed from the three existing readings, so a
        // reader can check it without trusting a fourth accumulator.
        assert_eq!(
            split.ep_cycle_ns(),
            split.ep_ns() + split.stage_ns[ST_PLAN] + split.stage_ns[ST_EXPERT]
        );
    }

    #[test]
    fn the_ep_split_saturates_and_the_closure_check_is_not_vacuous() {
        // Parts above the window can only come from a bracket armed outside the
        // ep window (e.g. on the split pre hook, which runs inside phase_a): the
        // residual saturates at zero and the closure reports the inconsistency.
        let hot = PrefillStageStep::account(1, [0; N_NAMED], 10, 1, 3, 0)
            .with_parts([0, 1_000_000, 0])
            .with_ep_parts([600_000, 600_000, 0, 0]);
        assert_eq!(hot.ep_ns(), 1_000_000);
        assert_eq!(hot.ep_parts_sum_ns(), 1_200_000);
        assert_eq!(hot.ep_rem_ns(), 0, "the residual saturates, never wraps");
        assert!(
            !hot.ep_closes(),
            "parts above ep must fail the closure, not pass silently"
        );
        // Inside the documented 1 percent bar the same shape is forgiven: a host
        // wall can sit a few us above the stream window it classifies, because the
        // window's edges are cudaEventRecords.
        let bar = PrefillStageStep::account(1, [0; N_NAMED], 10, 1, 3, 0)
            .with_parts([0, 1_000_000, 0])
            .with_ep_parts([400_000, 400_000, 100_000, 110_000]);
        assert_eq!(bar.ep_parts_sum_ns(), 1_010_000);
        assert_eq!(bar.ep_tolerance_ns(), 10_000);
        assert_eq!(bar.ep_rem_ns(), 0);
        assert!(bar.ep_closes(), "1 percent is the documented bar");
        let over = bar.with_ep_parts([400_000, 400_000, 100_000, 130_000]);
        assert!(!over.ep_closes(), "beyond 1 percent is a defect, not rounding");
        // The line still prints (a bad reading is visible, never a panic).
        assert!(hot.line().contains("ep_rem_ms=0.000"), "{}", hot.line());
        // The gate is stated on the sum of the two waits, not on one of them: a
        // combine-dominated window is as much a wait as a dispatch-dominated one.
        let combine = PrefillStageStep::account(1, [0; N_NAMED], 10, 1, 3, 0)
            .with_parts([0, 1_000_000, 0])
            .with_ep_parts([0, 100_000, 0, 400_000]);
        assert_eq!(combine.ep_wait_ns(), 500_000, "half is inside the bar");
        assert!(combine.ep_wait_dominates());
        let issue = combine.with_ep_parts([400_000, 100_000, 100_000, 100_000]);
        assert_eq!(issue.ep_wait_ns(), 200_000);
        assert!(!issue.ep_wait_dominates(), "the issue side does not dominate");
    }

    #[test]
    fn the_ep_split_laps_only_inside_an_open_forward() {
        // Disarmed: the stamp hands out nothing, so no bracket site reads a clock,
        // and a lap with a live stamp but no recorder accumulates nothing.
        assert!(!on().unwrap(), "the switch must be off in the test process");
        assert!(!active());
        assert!(ep_stamp().is_none());
        ep_lap(EP_DISP_WAIT, Some(std::time::Instant::now()));
        assert_eq!(test_ep_parts(), [0; N_EP_PARTS]);
        // Seed a recorder (the switch cannot be armed in the test process) and lap
        // the four parts the DeepEP device hook takes.
        test_install_recorder(8);
        assert!(active());
        for part in [EP_DISP_ISSUE, EP_DISP_WAIT, EP_COMB_ISSUE, EP_COMB_WAIT] {
            ep_lap(
                part,
                Some(std::time::Instant::now() - std::time::Duration::from_micros(100)),
            );
        }
        // None and an out-of-range part are no-ops, never panics.
        ep_lap(EP_DISP_ISSUE, None);
        ep_lap(N_EP_PARTS, Some(std::time::Instant::now()));
        let parts = test_ep_parts();
        for (i, v) in parts.iter().enumerate() {
            assert!((100_000..200_000).contains(v), "part {i} = {v}");
        }
        // Every lap is additive: a second lap of the same part adds, never
        // replaces, and the other parts do not move.
        ep_lap(
            EP_COMB_WAIT,
            Some(std::time::Instant::now() - std::time::Duration::from_micros(50)),
        );
        let again = test_ep_parts();
        assert!(again[EP_COMB_WAIT] > parts[EP_COMB_WAIT], "{again:?}");
        assert_eq!(again[EP_DISP_ISSUE], parts[EP_DISP_ISSUE]);
        assert_eq!(again[EP_COMB_ISSUE], parts[EP_COMB_ISSUE]);
        // A dropped recorder (an error path) takes the parts with it, so a later
        // forward can never inherit them.
        cancel();
        assert_eq!(test_ep_parts(), [0; N_EP_PARTS]);
        assert!(!active());
    }

    #[test]
    fn the_pgt_split_names_the_four_parts_in_order_and_closes_the_part() {
        // A 60 ms forward: prologue_final 30 ms, the prologue slice 30 ms and a pgt
        // part of 8 ms. The four pgt parts name 6.5 ms and the remainder (the
        // comp5b ensure plus the cut edges) is 1.5 ms.
        let named = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000];
        let plain = PrefillStageStep::account(8, named, 60_000_000, 43, 486, 0)
            .with_rest_parts([500_000, 300_000, 30_000_000])
            .with_pf_parts([30_000_000, 0, 0])
            .with_pfp_parts([1_000_000, 1_000_000, 8_000_000, 0, 1_000_000]);
        let split = plain.with_pgt_parts([3_000_000, 2_000_000, 1_000_000, 500_000]);
        assert_eq!(split.pgt_ns(), 8_000_000, "the pgt part keeps its reading");
        assert_eq!(split.pgt_parts_sum_ns(), 6_500_000);
        assert_eq!(split.pgt_rem_ns(), 1_500_000);
        assert!(
            split.pgt_closes(),
            "grow + prep + sl_bt + dense_bt + rem == pfp_pgt"
        );
        // A classification of the same windows: nothing above the four parts may
        // move, from the pgt part up to the forward total.
        assert_eq!(split.pfp_parts_ns, plain.pfp_parts_ns);
        assert_eq!(split.pf_parts_ns, plain.pf_parts_ns);
        assert_eq!(split.rest_parts_ns, plain.rest_parts_ns);
        assert_eq!(split.stage_ns, plain.stage_ns, "no named stage may move");
        assert_eq!(split.other_ns, plain.other_ns);
        assert_eq!(split.total_ns, plain.total_ns);
        assert!(split.pfp_closes());
        assert!(split.pf_closes());
        assert!(split.rest_closes());
        assert!(split.other_closes());
        // Field order on the line: appended after ep_rem_ms, the four parts in
        // PGT_PART_NAMES order, the computed remainder last.
        assert_eq!(PGT_PART_NAMES, ["grow", "prep", "sl_bt", "dense_bt"]);
        let line = split.line();
        assert!(
            line.contains(
                "ep_rem_ms=0.000 pgt_grow_ms=3.000 pgt_prep_ms=2.000 pgt_sl_bt_ms=1.000 \
                 pgt_dense_bt_ms=0.500 pgt_rem_ms=1.500 ffn_hc_ms=0.000 ffn_norm_ms=0.000 \
                 ffn_router_ms=0.000 ffn_route_ms=0.000 ffn_shexp_ms=0.000 ffn_rem_ms=0.000 ("
            ),
            "{line}"
        );
        let pos = |k: &str| line.find(k).unwrap_or_else(|| panic!("{k} missing: {line}"));
        for pair in [
            ("ep_rem_ms=", "pgt_grow_ms="),
            ("pgt_grow_ms=", "pgt_prep_ms="),
            ("pgt_prep_ms=", "pgt_sl_bt_ms="),
            ("pgt_sl_bt_ms=", "pgt_dense_bt_ms="),
            ("pgt_dense_bt_ms=", "pgt_rem_ms="),
        ] {
            assert!(
                pos(pair.0) < pos(pair.1),
                "{} must precede {}: {line}",
                pair.0,
                pair.1
            );
        }
        // A step that never saw a pgt mark keeps zeros and the whole part reads as
        // the remainder: the field shape is lane-independent, and that is also what
        // a mounted-geometry forward with an empty window would read.
        assert_eq!(plain.pgt_parts_ns, [0; N_PGT_PARTS]);
        assert_eq!(plain.pgt_rem_ns(), plain.pgt_ns());
        assert!(plain.pgt_closes());
        // A partially split part leaves the rest in the residual instead of
        // re-labelling it.
        let partial = plain.with_pgt_parts([1_000_000, 0, 0, 0]);
        assert_eq!(partial.pgt_parts_sum_ns(), 1_000_000);
        assert_eq!(partial.pgt_rem_ns(), 7_000_000);
        assert!(partial.pgt_closes());
    }

    #[test]
    fn the_pgt_split_saturates_and_the_closure_check_is_not_vacuous() {
        // A 4 ms pgt part is the field the closure is measured against; the
        // tolerance is the documented 1 percent, i.e. 40 us of re-rounding.
        let base = PrefillStageStep::account(1, [0; N_NAMED], 0, 1, 4, 0)
            .with_rest_parts([0, 0, 100_000_000])
            .with_pf_parts([100_000_000, 0, 0])
            .with_pfp_parts([0, 0, 4_000_000, 0, 0]);
        assert_eq!(base.pgt_ns(), 4_000_000);
        assert_eq!(base.pgt_tolerance_ns(), 40_000);
        // Inside the bar: forgiven (a cut on a 4 ms window re-rounds by <1 us, but
        // the bar is what the other splits use and this one must not be stricter).
        let bar = base.with_pgt_parts([2_000_000, 1_000_000, 500_000, 510_000]);
        assert_eq!(bar.pgt_parts_sum_ns(), 4_010_000);
        assert_eq!(bar.pgt_rem_ns(), 0, "the residual saturates, never wraps");
        assert!(bar.pgt_closes(), "1 percent is the documented bar");
        // Beyond the bar: a real defect (a pgt mark recorded outside the part), and
        // the line still prints so the reading is visible.
        let over = base.with_pgt_parts([2_000_000, 2_000_000, 500_000, 0]);
        assert_eq!(over.pgt_parts_sum_ns(), 4_500_000);
        assert_eq!(over.pgt_rem_ns(), 0);
        assert!(!over.pgt_closes(), "parts above pfp_pgt must fail the closure");
        assert!(over.line().contains("pgt_rem_ms=0.000"), "{}", over.line());
        // An empty part saturates at zero rather than wrapping.
        let empty = PrefillStageStep::default().with_pgt_parts([1, 1, 1, 1]);
        assert_eq!(empty.pgt_ns(), 0);
        assert_eq!(empty.pgt_rem_ns(), 0);
        assert!(!empty.pgt_closes(), "{}", empty.line());
    }

    #[test]
    fn the_pgt_split_averages_with_its_part() {
        let mut acc = PrefillStageAcc::default();
        assert_eq!(acc.pgt_parts_mean_ms(), [0.0; N_PGT_PARTS + 1]);
        for _ in 0..2 {
            acc.add(
                &PrefillStageStep::account(
                    8,
                    [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
                    60_000_000,
                    43,
                    486,
                    0,
                )
                .with_rest_parts([500_000, 300_000, 30_000_000])
                .with_pf_parts([30_000_000, 0, 0])
                .with_pfp_parts([1_000_000, 1_000_000, 8_000_000, 0, 1_000_000])
                .with_pgt_parts([3_000_000, 2_000_000, 1_000_000, 500_000]),
            );
        }
        assert_eq!(acc.pgt_parts_ns, [6_000_000, 4_000_000, 2_000_000, 1_000_000]);
        assert_eq!(acc.pgt_parts_mean_ms(), [3.0, 2.0, 1.0, 0.5, 1.5]);
        let summary = acc.summary_line();
        assert!(
            summary.contains(
                "ep_rem_ms=0.000 pgt_grow_ms=3.000 pgt_prep_ms=2.000 pgt_sl_bt_ms=1.000 \
                 pgt_dense_bt_ms=0.500 pgt_rem_ms=1.500 ffn_hc_ms=0.000 ffn_norm_ms=0.000 \
                 ffn_router_ms=0.000 ffn_route_ms=0.000 ffn_shexp_ms=0.000 ffn_rem_ms=0.000 \
                 (mean per prefill forward"
            ),
            "{summary}"
        );
        // The identity a parser can assert on any summary line (to within the
        // float print's own rounding): the four parts tile the pgt part.
        let g = acc.pgt_parts_mean_ms();
        let q = acc.pfp_parts_mean_ms();
        assert!(
            (g[..N_PGT_PARTS].iter().sum::<f64>() + g[N_PGT_PARTS] - q[PFP_PGT]).abs() < 1e-9,
            "{g:?} vs {q:?}"
        );
    }

    #[test]
    fn the_ffn_split_names_the_five_parts_in_order_and_closes_the_part() {
        // A 60 ms forward with a 20 ms ffn window: hc 6, norm 1, router 8, route 2
        // and shexp 2.5 ms name 19.5 ms, so the remainder (the marks' own edges
        // and the closing cut) is 0.5 ms.
        let named = [1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000];
        let plain = PrefillStageStep::account(8, named, 60_000_000, 43, 486, 0)
            .with_parts([20_000_000, 0, 0]);
        let split = plain.with_ffn_parts([6_000_000, 1_000_000, 8_000_000, 2_000_000, 2_500_000]);
        assert_eq!(split.ffn_ns(), 20_000_000, "ffn keeps its pre-split reading");
        assert_eq!(split.ffn_parts_sum_ns(), 19_500_000);
        assert_eq!(split.ffn_rem_ns(), 500_000);
        assert!(
            split.ffn_closes(),
            "hc + norm + router + route + shexp + rem == ffn"
        );
        // A classification of the same windows: nothing above the five parts may
        // move, from the ffn part up to the forward total.
        assert_eq!(split.parts_ns, plain.parts_ns, "ffn_ms keeps its window set");
        assert_eq!(split.stage_ns, plain.stage_ns, "no named stage may move");
        assert_eq!(split.other_ns, plain.other_ns);
        assert_eq!(split.total_ns, plain.total_ns);
        assert!(split.other_closes());
        assert!(split.rest_closes());
        // The preregistered rules: 8 of 20 ms is 40 percent, under the half bar;
        // the remainder is 2.5 percent, far under its own bar.
        assert_eq!(split.ffn_parts_ns[FFN_ROUTER], 8_000_000);
        assert!(
            !split.ffn_router_dominates(),
            "8 of 20 ms must not read as router-dominated"
        );
        assert!(!split.ffn_rem_dominates());
        let over_half =
            plain.with_ffn_parts([6_000_000, 1_000_000, 10_000_000, 1_000_000, 1_000_000]);
        assert!(
            over_half.ffn_router_dominates(),
            "10 of 20 ms is the half bar"
        );
        // Field order on the line: appended after pgt_rem_ms, the five parts in
        // FFN_PART_NAMES order, the computed remainder last.
        assert_eq!(FFN_PART_NAMES, ["hc", "norm", "router", "route", "shexp"]);
        let line = split.line();
        assert!(
            line.contains(
                "pgt_rem_ms=0.000 ffn_hc_ms=6.000 ffn_norm_ms=1.000 ffn_router_ms=8.000 \
                 ffn_route_ms=2.000 ffn_shexp_ms=2.500 ffn_rem_ms=0.500 ("
            ),
            "{line}"
        );
        let pos = |k: &str| line.find(k).unwrap_or_else(|| panic!("{k} missing: {line}"));
        for pair in [
            ("pgt_rem_ms=", "ffn_hc_ms="),
            ("ffn_hc_ms=", "ffn_norm_ms="),
            ("ffn_norm_ms=", "ffn_router_ms="),
            ("ffn_router_ms=", "ffn_route_ms="),
            ("ffn_route_ms=", "ffn_shexp_ms="),
            ("ffn_shexp_ms=", "ffn_rem_ms="),
        ] {
            assert!(
                pos(pair.0) < pos(pair.1),
                "{} must precede {}: {line}",
                pair.0,
                pair.1
            );
        }
        // A step that never saw an ffn mark keeps zeros and the whole part reads as
        // the remainder: the field shape is lane-independent, and that is also what
        // a lane with the split unarmed reads.
        assert_eq!(plain.ffn_parts_ns, [0; N_FFN_PARTS]);
        assert_eq!(plain.ffn_rem_ns(), plain.ffn_ns());
        assert!(plain.ffn_closes());
        assert!(!plain.ffn_router_dominates(), "a zero window is not a verdict");
        assert!(
            plain.ffn_rem_dominates(),
            "an unmarked window is all remainder"
        );
        // A partially marked window leaves the rest in the remainder instead of
        // re-labelling it.
        let partial = plain.with_ffn_parts([1_000_000, 0, 0, 0, 0]);
        assert_eq!(partial.ffn_parts_sum_ns(), 1_000_000);
        assert_eq!(partial.ffn_rem_ns(), 19_000_000);
        assert!(partial.ffn_closes());
        // The run aggregate carries the same block: the lease reads the summary
        // line, so its shape is pinned here too.
        let mut acc = PrefillStageAcc::default();
        assert_eq!(acc.ffn_parts_mean_ms(), [0.0; N_FFN_PARTS + 1]);
        acc.add(&split);
        assert_eq!(
            acc.ffn_parts_ns,
            [6_000_000, 1_000_000, 8_000_000, 2_000_000, 2_500_000]
        );
        assert_eq!(acc.ffn_parts_mean_ms(), [6.0, 1.0, 8.0, 2.0, 2.5, 0.5]);
        let summary = acc.summary_line();
        assert!(
            summary.contains(
                "pgt_rem_ms=0.000 ffn_hc_ms=6.000 ffn_norm_ms=1.000 ffn_router_ms=8.000 \
                 ffn_route_ms=2.000 ffn_shexp_ms=2.500 ffn_rem_ms=0.500 (mean per prefill forward"
            ),
            "{summary}"
        );
        // The identity a parser can assert on any summary line: the five parts
        // tile the ffn part.
        let h = acc.ffn_parts_mean_ms();
        let q = acc.parts_mean_ms();
        assert!(
            (h[..N_FFN_PARTS].iter().sum::<f64>() + h[N_FFN_PARTS] - q[PART_FFN]).abs() < 1e-9,
            "{h:?} vs {q:?}"
        );
    }

    #[test]
    fn the_ffn_split_saturates_and_the_closure_check_is_not_vacuous() {
        // A 4 ms ffn window is the field the closure is measured against; the
        // tolerance is the documented 1 percent, i.e. 40 us of re-rounding.
        let base = PrefillStageStep::account(1, [0; N_NAMED], 0, 1, 5, 0)
            .with_parts([4_000_000, 0, 0]);
        assert_eq!(base.ffn_ns(), 4_000_000);
        assert_eq!(base.ffn_tolerance_ns(), 40_000);
        // Inside the bar: forgiven (four cuts on a 4 ms window re-round by <1 us,
        // but the bar is what the other splits use and this one must not be
        // stricter).
        let bar = base.with_ffn_parts([1_000_000, 1_000_000, 1_000_000, 510_000, 500_000]);
        assert_eq!(bar.ffn_parts_sum_ns(), 4_010_000);
        assert_eq!(bar.ffn_rem_ns(), 0, "the remainder saturates, never wraps");
        assert!(bar.ffn_closes(), "1 percent is the documented bar");
        // Beyond the bar: a real defect (an ffn mark recorded outside the ffn
        // window), and the line still prints so the reading is visible.
        let over = base.with_ffn_parts([2_000_000, 2_000_000, 500_000, 0, 0]);
        assert_eq!(over.ffn_parts_sum_ns(), 4_500_000);
        assert_eq!(over.ffn_rem_ns(), 0);
        assert!(!over.ffn_closes(), "parts above ffn must fail the closure");
        assert!(over.line().contains("ffn_rem_ms=0.000"), "{}", over.line());
        // An empty window saturates at zero rather than wrapping.
        let empty = PrefillStageStep::default().with_ffn_parts([1, 1, 1, 1, 1]);
        assert_eq!(empty.ffn_ns(), 0);
        assert_eq!(empty.ffn_rem_ns(), 0);
        assert!(!empty.ffn_closes(), "{}", empty.line());
        assert!(!empty.ffn_router_dominates());
    }

    #[test]
    fn a_ffn_mark_is_a_fifth_classification_not_a_tag() {
        // The mark keeps the primary tag ST_FFN, so `ffn_ms` can never move; the
        // tests reach the armed body directly (a device is needed to record).
        assert_eq!(FFN_PART_NAMES.len(), N_FFN_PARTS);
        for (i, name) in FFN_PART_NAMES.iter().enumerate() {
            assert_eq!(
                TAG_NAMES[ST_FFN], "ffn",
                "the primary tag stays the ffn part"
            );
            assert!(!name.is_empty());
            assert!(i < N_FFN_PARTS);
        }
        assert_eq!(PART_FFN, 0, "ffn is the first part of the other split");
        assert_eq!(PART_FFN + ST_FFN, ST_FFN, "ffn keeps the other split's index base");
        // The armed body with no recorder installed records nothing and moves no
        // counter, exactly like the other mark kinds.
        let before = recorded_marks();
        mark_ffn_test(FFN_ROUTER);
        assert_eq!(recorded_marks(), before);
        assert!(!active());
    }

    #[test]
    fn a_pgt_mark_is_admitted_only_inside_the_pgt_part() {
        // The structural rule that keeps this split from moving the part it
        // classifies: a pgt mark records only while the window it lands in is the
        // PFP_PGT part, and only while the shared opening-window latch is open.
        assert!(pgt_mark_admitted(true, Some(PFP_PGT as u8)));
        assert!(
            !pgt_mark_admitted(false, Some(PFP_PGT as u8)),
            "the pf_prologue latch still applies after the first dense mark"
        );
        for other in [PFP_STAGE, PFP_EMBED, PFP_MASK, PFP_BLOCK] {
            assert!(
                !pgt_mark_admitted(true, Some(other as u8)),
                "part {other} is not the pgt window"
            );
        }
        assert!(
            !pgt_mark_admitted(true, Some(PFP_NONE)),
            "a window with no part is not the pgt window"
        );
        assert!(!pgt_mark_admitted(true, None), "no window open yet");
    }

    #[test]
    fn the_two_groups_refuse_a_capture_and_the_decode_graph_lane_by_name() {
        // The switch cannot be armed inside the test process, so the two refusal
        // paths are pinned through the latch-free test entry points. A capture is
        // refused before the recorder is installed, and a mark that finds itself
        // inside one drops the recorder instead of stamping an event whose replay
        // would re-stamp it. Both groups are pinned under ONE arm/disarm window:
        // the capture guard is process-global, so two tests arming it in parallel
        // would race.
        assert!(!decode_active());
        assert!(!active());
        assert!(!decode_skip_reasons().contains(&"inside_capture"));
        assert!(!skip_reasons().contains(&"inside_capture"));
        let before = decode_recorded_marks();
        let before_prefill = recorded_marks();
        ig_kernels::ep_capture_guard::arm();
        assert!(
            decode_begin_step_test(8).unwrap().is_none(),
            "a captured step must not open a recorder"
        );
        assert!(
            decode_skip_reasons().contains(&"inside_capture"),
            "the capture refusal must be named"
        );
        assert!(!decode_active());
        decode_mark_test(D_ATTN);
        assert!(!decode_active(), "a mark inside a capture must drop the recorder");
        assert_eq!(decode_recorded_marks(), before);
        // The prefill group (the other split included) refuses the same way.
        assert!(
            begin_batch_test([128usize, 128].into_iter()).unwrap().is_none(),
            "a captured prefill forward must not open a recorder"
        );
        assert!(
            skip_reasons().contains(&"inside_capture"),
            "the prefill capture refusal must be named"
        );
        assert!(!active());
        mark_test(ST_FFN);
        mark_test(ST_EP);
        mark_test(ST_LTAIL);
        mark_test(ST_SEAM);
        mark_test(ST_UNROPE);
        mark_test(ST_PF);
        mark_kv_test(KV_STORE);
        mark_kv_test(KV_MIRROR);
        mark_kv_test(KV_RING);
        mark_pf_test(PF_PROLOGUE);
        mark_pf_test(PF_SETUP_KV);
        mark_pf_test(PF_FINAL);
        mark_slice_test(SL_SETUP_W);
        mark_slice_test(SL_FIRST_DENSE);
        mark_slice_end_test();
        mark_first_dense_test();
        // The pf_prologue split's part marks refuse by name too.
        for part in 0..N_PFP_PARTS {
            mark_pfp_test(part);
        }
        // The pgt split's marks (the four parts and the remainder window) refuse
        // the same way; the out-of-range part is a no-op, never a panic.
        for part in 0..N_PGT_PARTS {
            mark_pgt_test(part);
        }
        mark_pgt_test(N_PGT_PARTS);
        assert!(
            !active(),
            "a split mark inside a capture must drop the recorder"
        );
        // The ep split adds no device call (a host wall is capture-legal), but the
        // captured forward dropped its recorder at the first refused mark, so a
        // bracket reached here accumulates nothing and can never print a part.
        ep_lap(EP_DISP_ISSUE, Some(std::time::Instant::now()));
        ep_lap(EP_DISP_WAIT, Some(std::time::Instant::now()));
        ep_lap(EP_COMB_ISSUE, Some(std::time::Instant::now()));
        ep_lap(EP_COMB_WAIT, Some(std::time::Instant::now()));
        assert_eq!(test_ep_parts(), [0; N_EP_PARTS]);
        assert_eq!(recorded_marks(), before_prefill);
        ig_kernels::ep_capture_guard::disarm();
        // Disarmed again: the armed bodies are inert (the switch is off, so no
        // recorder was ever installed) and no new refusal is printed.
        let seen = skip_reasons().len();
        mark_test(ST_FFN);
        mark_pf_test(PF_FINAL);
        mark_pfp_test(PFP_STAGE);
        mark_pgt_test(PGT_GROW);
        mark_pgt_test(N_PGT_PARTS);
        mark_pgt_test(PGT_NONE as usize);
        mark_slice_test(SL_SETUP_W);
        mark_slice_end_test();
        mark_first_dense_test();
        assert_eq!(skip_reasons().len(), seen);
        assert!(!active());
        // The captured decode graph is refused at the engine's dispatch point and
        // the refusal latches: later steps do not re-arm (a replayed step records
        // nothing), and no line is ever printed for that run.
        assert!(!decode_skip_reasons().contains(&"graph_lane"));
        decode_refuse_lane_test("graph_lane", "where=forward_dp_batch_states");
        assert!(decode_skip_reasons().contains(&"graph_lane"));
        assert!(decode_begin_step_test(8).unwrap().is_none());
        assert!(!decode_active());
        assert_eq!(decode_recorded_marks(), before);
        // Leave the process latch clean for the other tests.
        DECODE_REFUSED_RUN.store(false, Ordering::Relaxed);
    }
}
