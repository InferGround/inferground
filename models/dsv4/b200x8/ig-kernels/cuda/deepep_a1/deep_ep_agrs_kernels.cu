/* deep_ep_agrs_kernels.cu -- Stage-1.4 S4-lite-EP3 W2 AgRs transport kernels.
 *
 * Four small kernels implement the AgRs (all-gather / reduce-scatter) carrier
 * on top of the VMM symmetric heap the host container maps:
 *
 *   agrs_epoch_tick_kernel  one thread, increments this rank's local epoch.
 *   agrs_ag_push_kernel     world blocks; block p writes this rank's token row
 *                           (hidden bf16 + top-k ids/weights) into peer p's
 *                           staging row [rank], then release-stores ag_ready.
 *   agrs_ag_fetch_kernel    world blocks; block p spins (timed, trap on
 *                           timeout) on peer p's ag_ready and copies the row
 *                           into the engine's receive buffers.
 *   agrs_rs_kernel          publishes this rank's partial rows, spins on every
 *                           peer's rs_ready, then reduces the own-token row
 *                           with one fp32 accumulator in ASCENDING source rank
 *                           order, skipping ranks that own no expert of the
 *                           token -- the upstream intranode.cu combine order.
 *
 * Visibility follows the upstream TRT-LLM / DeepEP one-sided pattern: writes
 * are fenced (fence.acq_rel.sys) before a release store, readers poll with an
 * acquire load at system scope, and every wait is bounded by NUM_TIMEOUT_CYCLES
 * with trap() on expiry (fail loud, never a silent hang).
 *
 * Stage-2 round-6 V6 (2026-10-23): IG_AGRS_WAIT_TRACE (default 0 = shipped)
 * arms a device-side trace of the combine wait. The switch allocates one
 * AgrsTraceRing in deep_ep_buffer_create and launches agrs_rs_kernel_traced,
 * which records one entry per combine from thread 0 (deep_ep_agrs_trace.h):
 * t_kernel_start_ns (first statement of the kernel body), t_copy_done_ns
 * (after the partial copy + memory_fence + the pre-flag __syncthreads),
 * t_publish_ns (immediately after the released rs_ready store), wait_ns
 * (t_ready - t_enter, as in the first version), t_ready_ns, the first
 * ready-poll instant of every peer (0 plus an already_ready_mask bit when the
 * peer was already ready at the first poll) and work_ns. The three transport
 * instants let the dump split our own publish path into prep (copy + fence +
 * barrier) and flag (the released store), independently of any peer, and
 * kernel_total = t_ready - t_kernel_start bounds the whole traced kernel. The
 * timestamps come from %globaltimer, a per-GPU nanosecond counter: CUDA 13
 * removed the cudaDeviceProp clock-rate field, so the trace records time
 * directly instead of clock64() cycles. The shipped agrs_rs_kernel keeps its
 * exact pre-change signature and PTX: the traced kernel is a separate entry
 * point with the extra ring pointer, so the default path can never move. The
 * trace is device-side only (no host call, allocation or synchronisation),
 * hence graph-safe: each replay appends one ring entry.
 *
 * The same switch also arms the cross-rank clock comparability probe: every
 * rank launches agrs_clock_probe_kernel (1 thread, host-mapped destination)
 * immediately after the same device-wide intranode barrier at buffer_sync, so
 * the dump can state whether the per-GPU %globaltimer really is a common
 * timebase. That decision is what makes (or forbids) an absolute comparison of
 * t_publish_ns across rank logs.
 *
 * Buffer-reuse safety without an acknowledgement round (single staging set):
 * layer L+1's AG push is stream-ordered after layer L's RS kernel, and layer
 * L's RS completes only after reading every peer's published partial rows; the
 * expert chain runs strictly between AG and RS. Therefore by the time any rank
 * overwrites a staging row, every consumer of the previous layer has finished.
 *
 * English-only code.
 */
#include "deep_ep_agrs.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

#include "configs.cuh"
#include "utils.cuh"

using deep_ep_a1::AgrsLayout;

namespace {

/* Contiguous expert -> rank map (exact division is enforced by the C ABI). */
__device__ __forceinline__ uint32_t agrs_dev_owner(int64_t expert, uint32_t n_expert,
                                                   uint32_t world) {
    const uint32_t per = (n_expert / world) > 0 ? (n_expert / world) : 1;
    const uint32_t r = static_cast<uint32_t>(expert) / per;
    return r < world - 1 ? r : world - 1;
}

__device__ __forceinline__ uint32_t agrs_epoch_of(const uint8_t* own, AgrsLayout lay) {
    return static_cast<uint32_t>(
        deep_ep::ld_acquire_sys_global(reinterpret_cast<const int*>(own + lay.epoch_off)));
}

/* Nanosecond timestamp for the IG_AGRS_WAIT_TRACE ring. %globaltimer is a
 * free-running per-GPU counter ticking in nanoseconds, so no SM clock rate is
 * needed anywhere (CUDA 13 removed the cudaDeviceProp clock-rate field, which
 * the earlier clock64()-cycle version depended on). It is per-GPU and not
 * synchronised across ranks: durations are comparable, absolute values are
 * not, so the dump prints t_enter_ns but never compares it across ranks. */
__device__ __forceinline__ uint64_t agrs_globaltimer_ns() {
    uint64_t t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

/* Bounded spin: returns only when *flag >= epoch, traps after NUM_TIMEOUT_CYCLES. */
__device__ __forceinline__ void agrs_wait_ready(const int* flag, uint32_t epoch, uint32_t rank,
                                                uint32_t peer, const char* what) {
    const int64_t start = clock64();
    while (static_cast<uint32_t>(deep_ep::ld_acquire_sys_global(flag)) < epoch) {
        if (static_cast<uint64_t>(clock64() - start) > NUM_TIMEOUT_CYCLES) {
            printf("AgRs timeout: rank %u waiting for %s of rank %u (epoch %u)\n", rank, what,
                   peer, epoch);
            deep_ep::trap();
        }
    }
}

/* One poll of a peer's ready flag: exactly the shipped acquire-load predicate. */
__device__ __forceinline__ bool agrs_peer_ready(const int* flag, uint32_t epoch) {
    return static_cast<uint32_t>(deep_ep::ld_acquire_sys_global(flag)) >= epoch;
}

/* Traced wait (IG_AGRS_WAIT_TRACE only): the same acquire-load predicate and the
 * same NUM_TIMEOUT_CYCLES bound as agrs_wait_ready, plus the two observations
 * the shipped loop cannot report.
 *
 *   *already_ready  true when the peer was ALREADY ready at the very first poll
 *                   (i.e. it published before this rank started polling). The
 *                   return value is then 0: the peer's lag relative to our own
 *                   publish is not observable on this rank, so 0 marks "already
 *                   visible" and the caller records the already_ready bit.
 *   return          %globaltimer of the first poll that saw the peer ready,
 *                   i.e. the instant the spinning loop exits.
 *
 * The extra pre-check and the single %globaltimer read on exit are the whole
 * instrument: the spin itself is the shipped one. */
__device__ __forceinline__ uint64_t agrs_wait_ready_stamped(const int* flag, uint32_t epoch,
                                                            uint32_t rank, uint32_t peer,
                                                            const char* what, bool* already_ready) {
    if (agrs_peer_ready(flag, epoch)) {
        *already_ready = true;
        return 0;
    }
    *already_ready = false;
    const int64_t start = clock64();
    while (!agrs_peer_ready(flag, epoch)) {
        if (static_cast<uint64_t>(clock64() - start) > NUM_TIMEOUT_CYCLES) {
            printf("AgRs timeout: rank %u waiting for %s of rank %u (epoch %u)\n", rank, what,
                   peer, epoch);
            deep_ep::trap();
        }
    }
    return agrs_globaltimer_ns();
}

__global__ void agrs_epoch_tick_kernel(int* epoch) {
    if (threadIdx.x == 0) {
        deep_ep::atomic_add_release_sys_global(epoch, 1);
    }
}

__global__ void agrs_ag_push_kernel(const __nv_bfloat16* __restrict__ x,
                                    const int64_t* __restrict__ topk_idx,
                                    const float* __restrict__ topk_weights, void* const* peer_ptrs,
                                    uint64_t stage_off, uint32_t rank, uint32_t world,
                                    uint32_t hidden, uint32_t topk, uint32_t n_expert,
                                    AgrsLayout lay) {
    const uint32_t peer = blockIdx.x;
    if (peer >= world) return;
    uint8_t* own = static_cast<uint8_t*>(peer_ptrs[rank]) + stage_off;
    uint8_t* dst_region = static_cast<uint8_t*>(peer_ptrs[peer]) + stage_off;
    const uint32_t epoch = agrs_epoch_of(own, lay);

    /* Contribution counts of MY token: how many of its top-k experts each rank
     * owns. Written once, into my own region; the reduce-scatter reads them to
     * reproduce the upstream topk_ranks skip set. */
    if (peer == 0 && threadIdx.x < world) {
        uint32_t count = 0;
        for (uint32_t j = 0; j < topk; ++j) {
            const int64_t e = topk_idx[j];
            if (e >= 0 && agrs_dev_owner(e, n_expert, world) == threadIdx.x) ++count;
        }
        reinterpret_cast<uint32_t*>(own + lay.contrib_off)[threadIdx.x] = count;
    }

    /* Hidden row: 8 bf16 per int4, row [rank]; hidden is a multiple of 8. */
    const int4* src4 = reinterpret_cast<const int4*>(x);
    int4* dst4 = reinterpret_cast<int4*>(dst_region + lay.ag_x_off) + (uint64_t)rank * (hidden / 8);
    const uint32_t n4 = hidden / 8;
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        dst4[i] = src4[i];
    }

    /* Sideband: ids are made local to the READING rank (upstream dispatch does
     * e - peer * experts_per_rank, -1 for remote slots) and remote weights are
     * zeroed, so the reader's existing local-to-global remap is unchanged. */
    const uint32_t per = (n_expert / world) > 0 ? (n_expert / world) : 1;
    if (threadIdx.x < topk) {
        const int64_t e = topk_idx[threadIdx.x];
        const bool mine = e >= 0 && agrs_dev_owner(e, n_expert, world) == peer;
        reinterpret_cast<int64_t*>(dst_region + lay.ag_ids_off)[(uint64_t)rank * topk + threadIdx.x] =
            mine ? (e - static_cast<int64_t>(peer) * per) : -1;
        reinterpret_cast<float*>(dst_region + lay.ag_w_off)[(uint64_t)rank * topk + threadIdx.x] =
            mine ? topk_weights[threadIdx.x] : 0.0f;
    }

    deep_ep::memory_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
        deep_ep::st_release_sys_global(
            reinterpret_cast<const int*>(dst_region + lay.ag_ready_off) + rank,
            static_cast<int>(epoch));
    }
}

__global__ void agrs_ag_fetch_kernel(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                                     uint32_t world, uint32_t hidden, uint32_t topk,
                                     __nv_bfloat16* __restrict__ recv_x,
                                     int64_t* __restrict__ recv_idx,
                                     float* __restrict__ recv_w, int32_t* __restrict__ recv_src,
                                     AgrsLayout lay) {
    const uint32_t peer = blockIdx.x;
    if (peer >= world) return;
    const uint8_t* own = static_cast<const uint8_t*>(peer_ptrs[rank]) + stage_off;
    const uint32_t epoch = agrs_epoch_of(own, lay);
    /* W2b fix: every field of source row peer is read from MY OWN staging region.
     * The hidden row is destination-independent (every copy holds the source
     * token), but the sideband is NOT: the push localizes ids/weights for the
     * DESTINATION rank, so only my region's slot[peer] carries the ids/weights
     * the engine's local->global remap expects (base = my rank * per). Reading
     * the peer's own slot[peer] handed the engine ids localized for the peer,
     * which the remap then shifted by (rank - peer) * per -- a wrong expert id,
     * and a rank-dependent one. The flag in my region is released only after the
     * peer's push into it wrote both the hidden row and the sideband, so this one
     * wait covers the whole row. */
    if (threadIdx.x == 0) {
        agrs_wait_ready(reinterpret_cast<const int*>(own + lay.ag_ready_off) + peer, epoch,
                        rank, peer, "all-gather row");
    }
    __syncthreads();

    const int4* src4 = reinterpret_cast<const int4*>(own + lay.ag_x_off + (uint64_t)peer * hidden * 2);
    int4* dst4 = reinterpret_cast<int4*>(recv_x + (uint64_t)peer * hidden);
    const uint32_t n4 = hidden / 8;
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        dst4[i] = src4[i];
    }
    if (threadIdx.x < topk) {
        recv_idx[(uint64_t)peer * topk + threadIdx.x] =
            reinterpret_cast<const int64_t*>(own + lay.ag_ids_off)[(uint64_t)peer * topk
                                                                   + threadIdx.x];
        recv_w[(uint64_t)peer * topk + threadIdx.x] =
            reinterpret_cast<const float*>(own + lay.ag_w_off)[(uint64_t)peer * topk
                                                               + threadIdx.x];
    }
    if (threadIdx.x == 0) {
        /* R=1 decode: every row is the sole token of its owner rank, which is
         * exactly what upstream dispatch records as recv_src_idx. */
        recv_src[peer] = 0;
    }
}

/* Cross-rank clock comparability probe (IG_AGRS_WAIT_TRACE only, startup only).
 *
 * Every rank launches this 1-thread kernel on its own stream immediately after
 * the same device-wide intranode barrier (deep_ep_buffer_sync), so the samples
 * are taken as simultaneously as the API allows: the barrier releases all ranks
 * together and the probe reads %globaltimer and clock64() a few instructions
 * later. The destination is HOST-MAPPED (zero-copy) memory, so the host reads
 * the sample directly, with no D2H copy. `seq` is the round number and is
 * recorded, so lines from different ranks can be aligned by round.
 *
 * The dump compares the ranks' globaltimer_ns within one round (spread over
 * ranks): a spread within a few us means absolute t_publish_ns values ARE
 * comparable across rank logs, hundreds of us means they are not. clock64() is
 * recorded as the control: it is a per-SM cycle counter with no common origin,
 * so it must not be used for cross-rank arithmetic. */
__global__ void agrs_clock_probe_kernel(deep_ep_a1::AgrsClockProbe* probe, uint32_t seq) {
    if (threadIdx.x == 0 && probe != nullptr && seq >= 1
        && seq <= deep_ep_a1::kAgrsClockProbeRounds) {
        deep_ep_a1::AgrsClockProbeSample sample;
        sample.seq = seq;
        sample.globaltimer_ns = agrs_globaltimer_ns();
        sample.clock64_value = clock64();
        probe->samples[seq - 1] = sample;
        /* Host-mapped destination: flush the store before the kernel retires. */
        __threadfence_system();
    }
}

/* Shared reduce-scatter body of the shipped and the traced instantiation.
 *
 * TRACE is the compile-time IG_AGRS_WAIT_TRACE arm (false = shipped). It is a
 * template parameter, so the shipped body carries exactly the original code:
 * with TRACE == false the trace pointer is unused and every trace statement
 * below sits in an `if constexpr (TRACE)` block that is discarded at compile
 * time. `agrs_rs_kernel` is therefore the pre-change PTX (the A1 gate
 * scripts/dsv4/agrs-wait-trace-check.sh diffs it at sm_90a and sm_100a); the
 * traced arm is a SEPARATE entry point with the extra ring pointer, so the
 * shipped signature and code generation cannot move.
 *
 * With TRACE == true thread 0 records one ring entry per invocation:
 *   t_kernel_start_ns  %globaltimer at the first statement of the kernel body,
 *                      i.e. the instant the RS kernel starts on this rank
 *   t_copy_done_ns     %globaltimer immediately after the partial copy +
 *                      memory_fence() + the pre-flag __syncthreads(), i.e. the
 *                      instant our 64 KiB publish copy is complete and fenced
 *   t_publish_ns       %globaltimer immediately after the released rs_ready
 *                      store, i.e. the instant our own partial is visible
 *   wait_ns            ready instant - t_enter_ns (the first version's wait)
 *   t_ready_ns         %globaltimer when the last peer was seen ready
 *   peer_first_ns[p]   %globaltimer of the first poll that saw peer p ready
 *                      (0 when peer p was already ready at the first poll)
 *   already_ready_mask bit p set exactly for those "already ready at first
 *                      poll" peers, so 0 in peer_first_ns[p] is unambiguous
 *   work_ns            done instant - t_ready_ns
 * The transport split is derived on the host: prep = t_copy_done -
 * t_kernel_start (our own copy + fence + barrier), flag = t_publish -
 * t_copy_done (the released flag store), kernel_total = t_ready - t_kernel_start
 * (the whole kernel up to all peers ready). The engine adds the launch gap
 * (expert chain end -> just before this launch) with its own event pair; the
 * kernel cannot see the queue before its first instruction.
 * The extra barrier after the reduce exists only in the traced instantiation:
 * it makes `work` cover the whole block instead of thread 0's own last row.
 * %globaltimer ticks in nanoseconds on each GPU, so the dump needs no clock
 * rate (CUDA 13 removed the cudaDeviceProp clock-rate field). Slot k =
 * atomicAdd on the ring counter, i.e. the k-th combine of the process; past
 * kAgrsTraceRingSlots the counter keeps counting and the record is dropped
 * (the dump reports it). No host call, allocation or synchronisation is added,
 * so a captured graph records the traced kernel and every replay appends one
 * entry. */
template <bool TRACE>
__device__ __forceinline__ void agrs_rs_body(void* const* peer_ptrs, uint64_t stage_off,
                                             uint32_t rank, uint32_t world, uint32_t hidden,
                                             const __nv_bfloat16* __restrict__ partial,
                                             __nv_bfloat16* __restrict__ out, AgrsLayout lay,
                                             deep_ep_a1::AgrsTraceRing* trace) {
    /* Trace t_kernel_start: the first statement of the body, before any copy
     * or flag work. Thread 0 only; the traced instantiation is a whole-block
     * launch and thread 0's first instruction is the kernel-start proxy. */
    [[maybe_unused]] uint64_t t_kernel_start_ns = 0;
    if constexpr (TRACE) {
        if (threadIdx.x == 0) t_kernel_start_ns = agrs_globaltimer_ns();
    }
    uint8_t* own = static_cast<uint8_t*>(peer_ptrs[rank]) + stage_off;
    const uint32_t epoch = agrs_epoch_of(own, lay);

    /* Publish my partial rows (row t = my partial for token t) into my region. */
    const int4* src4 = reinterpret_cast<const int4*>(partial);
    int4* dst4 = reinterpret_cast<int4*>(own + lay.rs_off);
    const uint32_t total4 = world * hidden / 8;
    for (uint32_t i = threadIdx.x; i < total4; i += blockDim.x) {
        dst4[i] = src4[i];
    }
    deep_ep::memory_fence();
    __syncthreads();
    /* Trace t_copy_done: the partial copy, the block-wide fence.acq_rel.sys and
     * the pre-flag barrier have all completed, so prep_us = t_copy_done -
     * t_kernel_start is exactly our own publish copy path. */
    [[maybe_unused]] uint64_t t_copy_done_ns = 0;
    if constexpr (TRACE) {
        if (threadIdx.x == 0) t_copy_done_ns = agrs_globaltimer_ns();
    }
    /* Trace t_publish: the released store below is the instant this rank's
     * partial rows became visible to every peer, so the %globaltimer read
     * immediately after it is the publish instant every later lag is measured
     * from. */
    [[maybe_unused]] uint64_t t_publish_ns = 0;
    if (threadIdx.x == 0) {
        deep_ep::st_release_sys_global(reinterpret_cast<const int*>(own + lay.rs_ready_off),
                                       static_cast<int>(epoch));
        if constexpr (TRACE) t_publish_ns = agrs_globaltimer_ns();
    }
    __syncthreads();

    /* Trace t_enter: the instant immediately before the peer wait starts. */
    [[maybe_unused]] uint64_t t_enter_ns = 0;
    if constexpr (TRACE) {
        if (threadIdx.x == 0) t_enter_ns = agrs_globaltimer_ns();
    }

    /* Traced-arm observations, written by thread 0 only and stored in the ring
     * entry below: the first ready poll of every peer and the mask of peers
     * that were already ready at the first poll (their peer_first_ns entry
     * stays 0, so the mask is what distinguishes "already there" from "not
     * filled"). */
    [[maybe_unused]] uint64_t peer_first_ns[deep_ep_a1::kAgrsTraceMaxPeers] = {};
    [[maybe_unused]] uint64_t already_ready_mask = 0;

    /* Wait for every peer's reduce-scatter flag: the shipped tight spin on
     * thread 0 over the world peers in ascending order. The barrier below is
     * the single point after which every peer flag is known ready, so the
     * reduce reads exactly what it read before. The traced arm runs the same
     * spin through agrs_wait_ready_stamped, which adds only the first-poll
     * pre-check and the exit timestamp. */
    if (threadIdx.x == 0) {
        if constexpr (TRACE) {
            for (uint32_t peer = 0; peer < world; ++peer) {
                bool already = false;
                const uint64_t first = agrs_wait_ready_stamped(
                    reinterpret_cast<const int*>(static_cast<const uint8_t*>(peer_ptrs[peer])
                                                 + stage_off + lay.rs_ready_off),
                    epoch, rank, peer, "reduce-scatter partials", &already);
                if (peer < deep_ep_a1::kAgrsTraceMaxPeers) {
                    peer_first_ns[peer] = first;
                    if (already) already_ready_mask |= (1ull << peer);
                }
            }
        } else {
            for (uint32_t peer = 0; peer < world; ++peer) {
                agrs_wait_ready(
                    reinterpret_cast<const int*>(static_cast<const uint8_t*>(peer_ptrs[peer])
                                                 + stage_off + lay.rs_ready_off),
                    epoch, rank, peer, "reduce-scatter partials");
            }
        }
    }
    __syncthreads();

    /* Trace t_ready: the barrier above is the whole block's "all peers ready"
     * point, so thread 0's %globaltimer is the ready instant. */
    [[maybe_unused]] uint64_t t_ready_ns = 0;
    if constexpr (TRACE) {
        if (threadIdx.x == 0) t_ready_ns = agrs_globaltimer_ns();
    }

    /* Ascending source rank, single fp32 accumulator, non-owner ranks skipped:
     * the upstream combine order (intranode.cu topk_ranks ascending). */
    const uint32_t* contrib = reinterpret_cast<const uint32_t*>(own + lay.contrib_off);
    const __nv_bfloat16* base[8];
    uint32_t n_src = 0;
    for (uint32_t s = 0; s < world; ++s) {
        if (contrib[s] == 0) continue;
        base[n_src++] = reinterpret_cast<const __nv_bfloat16*>(
                            static_cast<const uint8_t*>(peer_ptrs[s]) + stage_off + lay.rs_off)
                        + (uint64_t)rank * hidden;
    }
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < n_src; ++s) {
            acc += __bfloat162float(base[s][i]);
        }
        out[i] = __float2bfloat16(acc);
    }

    /* Trace record: after the reduce (traced-only barrier, see above), one
     * atomicAdd for the slot index and one 120 B store, on thread 0 only. The
     * stored value includes the three transport instants (kernel start, copy
     * done, publish), so the dump derives prep / flag / kernel_total without
     * another read. */
    if constexpr (TRACE) {
        __syncthreads();
        if (threadIdx.x == 0 && trace != nullptr) {
            const uint64_t t_done_ns = agrs_globaltimer_ns();
            const uint32_t slot = atomicAdd(&trace->count, 1u);
            if (slot < deep_ep_a1::kAgrsTraceRingSlots) {
                deep_ep_a1::AgrsTraceRecord record;
                record.t_kernel_start_ns = t_kernel_start_ns;
                record.t_copy_done_ns = t_copy_done_ns;
                record.t_publish_ns = t_publish_ns;
                record.wait_ns = t_ready_ns - t_enter_ns;
                record.t_ready_ns = t_ready_ns;
                for (uint32_t p = 0; p < deep_ep_a1::kAgrsTraceMaxPeers; ++p) {
                    record.peer_first_ns[p] = peer_first_ns[p];
                }
                record.work_ns = t_done_ns - t_ready_ns;
                record.already_ready_mask = already_ready_mask;
                trace->slots[slot] = record;
            }
        }
    }
}

/* Shipped entry point: exact pre-change signature and body (TRACE == false).
 * The PTX gate diffs agrs_rs_kernel against the pre-change commit verbatim. */
__global__ void agrs_rs_kernel(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                               uint32_t world, uint32_t hidden,
                               const __nv_bfloat16* __restrict__ partial,
                               __nv_bfloat16* __restrict__ out, AgrsLayout lay) {
    agrs_rs_body<false>(peer_ptrs, stage_off, rank, world, hidden, partial, out, lay, nullptr);
}

/* Traced entry point (IG_AGRS_WAIT_TRACE=1): same wait and reduce, one extra
 * ring pointer. Kept separate from agrs_rs_kernel so the shipped entry's
 * signature, register allocation and PTX cannot change with the trace switch. */
__global__ void agrs_rs_kernel_traced(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                                      uint32_t world, uint32_t hidden,
                                      const __nv_bfloat16* __restrict__ partial,
                                      __nv_bfloat16* __restrict__ out, AgrsLayout lay,
                                      deep_ep_a1::AgrsTraceRing* trace) {
    agrs_rs_body<true>(peer_ptrs, stage_off, rank, world, hidden, partial, out, lay, trace);
}

} // namespace

extern "C" {

int deep_ep_agrs_launch_tick(void* stage, uint64_t epoch_off, void* stream) {
    if (stage == nullptr) return 0;
    agrs_epoch_tick_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<int*>(static_cast<uint8_t*>(stage) + epoch_off));
    return cudaGetLastError() == cudaSuccess;
}

int deep_ep_agrs_launch_push(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                             uint32_t world, uint32_t hidden, uint32_t topk, uint32_t n_expert,
                             const void* x_bf16, const int64_t* topk_idx, const float* topk_weights,
                             AgrsLayout lay, void* stream) {
    agrs_ag_push_kernel<<<world, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), topk_idx, topk_weights, peer_ptrs,
        stage_off, rank, world, hidden, topk, n_expert, lay);
    return cudaGetLastError() == cudaSuccess;
}

int deep_ep_agrs_launch_fetch(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                              uint32_t world, uint32_t hidden, uint32_t topk, void* recv_x_bf16,
                              int64_t* recv_idx, float* recv_w, int32_t* recv_src, AgrsLayout lay,
                              void* stream) {
    agrs_ag_fetch_kernel<<<world, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        peer_ptrs, stage_off, rank, world, hidden, topk,
        reinterpret_cast<__nv_bfloat16*>(recv_x_bf16), recv_idx, recv_w, recv_src, lay);
    return cudaGetLastError() == cudaSuccess;
}

int deep_ep_agrs_launch_reduce_scatter(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                                       uint32_t world, uint32_t hidden, const void* partial_bf16,
                                       void* out_bf16, AgrsLayout lay, void* trace_ring,
                                       void* stream) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const __nv_bfloat16* partial = reinterpret_cast<const __nv_bfloat16*>(partial_bf16);
    __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(out_bf16);
    /* The trace arm is resolved at create (IG_AGRS_WAIT_TRACE) and never read
     * from the environment here, so this stays a pure host-side switch inside
     * a capture region: a null ring launches the shipped entry with its exact
     * pre-change signature, a non-null ring launches the traced entry. The
     * choice is constant for the life of the buffer, so a captured graph
     * records the same kernel its eager launch used. */
    deep_ep_a1::AgrsTraceRing* trace =
        static_cast<deep_ep_a1::AgrsTraceRing*>(trace_ring);
    if (trace != nullptr) {
        agrs_rs_kernel_traced<<<1, 1024, 0, s>>>(peer_ptrs, stage_off, rank, world, hidden,
                                                 partial, out, lay, trace);
    } else {
        agrs_rs_kernel<<<1, 1024, 0, s>>>(peer_ptrs, stage_off, rank, world, hidden, partial,
                                          out, lay);
    }
    return cudaGetLastError() == cudaSuccess;
}

/* Launch one round of the cross-rank clock probe (IG_AGRS_WAIT_TRACE only). The
 * host calls this at startup, immediately after a device-wide barrier and with
 * probe_dev the device alias of HOST-MAPPED memory, so the sample needs no D2H
 * copy. seq is the round number (1..kAgrsClockProbeRounds); the kernel stores
 * the sample at samples[seq - 1]. */
int deep_ep_agrs_launch_clock_probe(void* probe_dev, uint32_t seq, void* stream) {
    if (probe_dev == nullptr) return 0;
    agrs_clock_probe_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<deep_ep_a1::AgrsClockProbe*>(probe_dev), seq);
    return cudaGetLastError() == cudaSuccess;
}

} // extern "C"
