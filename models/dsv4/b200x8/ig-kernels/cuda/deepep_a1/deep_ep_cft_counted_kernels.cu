/* deep_ep_cft_counted_kernels.cu -- Q1 sub-item (iv) P-B counted-completion
 * carrier (route 2: reference-then-write on our own AgRs/VMM base).
 *
 * One kernel family per leg, mirroring the AgRs launch surface but replacing the
 * rendezvous flags with the counted protocol of deep_ep_cft_counted.h:
 *
 *   cft_tick_kernel      single source of the epoch (I-12), one thread.
 *   cft_ag_push_kernel   arm my witness, poison-prefill my row, write the AG
 *                        payload into every peer's current bank, then
 *                        fence.acq_rel.sys -> __syncthreads ->
 *                        st.release.sys.u64 C[d][s] -> st.release.sys witness (I-4).
 *   cft_ag_fetch_kernel  acquire the witness, four-state classify (U-1), verify
 *                        the row header, scan for poison residue, copy the row
 *                        into the engine buffers, advance the baseline (I-5).
 *   cft_rs_push_reduce_kernel  same publish chain for the combine leg partials,
 *                        then wait for every peer and reduce in ascending source
 *                        rank order with one fp32 accumulator (the upstream
 *                        combine order, so the sum matches upstream bit for bit).
 *
 * Every spin is bounded by NUM_TIMEOUT_CYCLES and ends in trap() on expiry or on
 * a stale witness: fail loud, never "timeout == complete" (I-7, F-4).
 *
 * English-only code.
 */
#include "deep_ep_cft_counted.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

#include "configs.cuh"
#include "utils.cuh"

using deep_ep_a1::CftCountedLayout;

namespace {

/* u64 forms of the AgRs order primitives (utils.cuh only carries the 32-bit
 * variants; R-5 is the reference for the pattern, this is its 64-bit extension
 * required by the uint64 counters of I-1). */
__device__ __forceinline__ void cft_st_relaxed_u64(uint64_t* addr, uint64_t value) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(addr), "l"(value) : "memory");
}
__device__ __forceinline__ void cft_st_release_u64(uint64_t* addr, uint64_t value) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(addr), "l"(value) : "memory");
}
__device__ __forceinline__ uint64_t cft_ld_acquire_u64(const uint64_t* addr) {
    uint64_t value;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(addr) : "memory");
    return value;
}
__device__ __forceinline__ uint64_t cft_ld_relaxed_u64(const uint64_t* addr) {
    uint64_t value;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(addr) : "memory");
    return value;
}

__device__ __forceinline__ uint32_t cft_epoch_of(const uint8_t* own, CftCountedLayout lay) {
    return static_cast<uint32_t>(
        deep_ep::ld_acquire_sys_global(reinterpret_cast<const int*>(own + lay.epoch_off)));
}

__device__ __forceinline__ void cft_stat_add(uint8_t* own, CftCountedLayout lay, uint32_t idx,
                                             uint64_t delta) {
    atomicAdd(reinterpret_cast<unsigned long long*>(own + lay.stats_off
                                                   + static_cast<uint64_t>(idx) * 8ull),
              static_cast<unsigned long long>(delta));
}

/* Bounded counted-completion wait (I-5/I-7, U-1). Returns the observed cumulative
 * counter value on completion; traps on a stale witness or on budget expiry. */
__device__ __forceinline__ uint64_t cft_wait_publish(uint8_t* own, CftCountedLayout lay,
                                                     uint32_t plane, uint32_t bank, uint32_t src,
                                                     uint32_t epoch, uint64_t target,
                                                     uint32_t rank, const char* what) {
    const uint64_t* tag = reinterpret_cast<const uint64_t*>(own + deep_ep_a1::cft_tag_off(
                                                                      lay, plane, bank, src));
    const uint64_t* ctr = reinterpret_cast<const uint64_t*>(own + deep_ep_a1::cft_ctr_off(
                                                                      lay, plane, bank, src));
    const int64_t start = clock64();
    for (;;) {
        const uint64_t observed_tag = cft_ld_acquire_u64(tag);
        const uint64_t observed_bytes = cft_ld_relaxed_u64(ctr);
        const uint32_t state =
            deep_ep_a1::cft_wait_state(observed_tag, observed_bytes, epoch, target);
        cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_POLL_TOTAL, 1);
        if (state == deep_ep_a1::CFT_WAIT_COMPLETE) {
            cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_POLL_ARRIVED, 1);
            return observed_bytes;
        }
        if (state == deep_ep_a1::CFT_WAIT_STALE) {
            cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_POLL_STALE, 1);
            cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_STALE_HITS, 1);
            printf("cft stale: rank %u %s src %u epoch %u tag 0x%llx (wrong bank or epoch desync)\n",
                   rank, what, src, epoch, static_cast<unsigned long long>(observed_tag));
            deep_ep::trap();
        }
        if (observed_tag == deep_ep_a1::kCftSentinel) {
            cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_POLL_SENTINEL, 1);
        } else {
            cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_POLL_BEHIND, 1);
        }
        if (static_cast<uint64_t>(clock64() - start) > NUM_TIMEOUT_CYCLES) {
            cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_POLL_TIMEOUT, 1);
            cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_TIMEOUT_HITS, 1);
            printf("cft timeout: rank %u %s src %u epoch %u tag 0x%llx bytes %llu target %llu\n",
                   rank, what, src, epoch, static_cast<unsigned long long>(observed_tag),
                   static_cast<unsigned long long>(observed_bytes),
                   static_cast<unsigned long long>(target));
            deep_ep::trap();
        }
    }
}

/* F-1(i): poison residue scan over one contiguous payload row. */
__device__ __forceinline__ void cft_check_poison(uint8_t* own, CftCountedLayout lay,
                                                 const uint64_t* row, uint64_t n_u64,
                                                 uint32_t rank, uint32_t src, const char* what) {
    uint64_t hits = 0;
    for (uint64_t i = threadIdx.x; i < n_u64; i += blockDim.x) {
        if (row[i] == deep_ep_a1::kCftPoisonU64) ++hits;
    }
    __shared__ uint64_t sh_hits;
    if (threadIdx.x == 0) sh_hits = 0;
    __syncthreads();
    if (hits > 0) atomicAdd(reinterpret_cast<unsigned long long*>(&sh_hits),
                            static_cast<unsigned long long>(hits));
    __syncthreads();
    if (threadIdx.x == 0 && sh_hits > 0) {
        cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_POISON_HITS, 1);
        printf("cft poison: rank %u %s src %u kept %llu poisoned u64 (payload incomplete)\n", rank,
               what, src, static_cast<unsigned long long>(sh_hits));
        deep_ep::trap();
    }
}

/* I-2: the publish shadow is the source's own record of what it has published;
 * the source never reads its own counter slot. */
__device__ __forceinline__ uint64_t cft_publish(uint8_t* own, uint8_t* remote,
                                                CftCountedLayout lay, uint32_t plane,
                                                uint32_t bank, uint32_t src, uint32_t dst,
                                                uint32_t epoch, uint64_t nbytes) {
    uint64_t* shadow = reinterpret_cast<uint64_t*>(own + deep_ep_a1::cft_shadow_off(lay, plane, dst));
    const uint64_t previous = cft_ld_relaxed_u64(shadow);
    const uint64_t next = previous + nbytes;
    cft_st_relaxed_u64(shadow, next);
    /* I-4 verbatim: payload already fully issued, then fence.acq_rel.sys and
     * __syncthreads() happened in the caller, then this release store. The
     * witness release that follows publishes exactly this value. */
    cft_st_release_u64(reinterpret_cast<uint64_t*>(remote + deep_ep_a1::cft_ctr_off(
                                                                 lay, plane, bank, src)),
                       next);
    cft_st_release_u64(reinterpret_cast<uint64_t*>(remote + deep_ep_a1::cft_tag_off(
                                                                 lay, plane, bank, src)),
                       epoch);
    cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_CTR_PUB_N, 1);
    cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_CTR_PUB_BYTES, nbytes);
    return next;
}

__device__ __forceinline__ void cft_poison_fill_u64(uint64_t* target, uint64_t n_u64) {
    for (uint64_t i = threadIdx.x; i < n_u64; i += blockDim.x) target[i] = deep_ep_a1::kCftPoisonU64;
}

__device__ __forceinline__ uint32_t cft_dev_owner(int64_t expert, uint32_t n_expert,
                                                  uint32_t world) {
    const uint32_t per = (n_expert / world) > 0 ? (n_expert / world) : 1;
    const uint32_t r = static_cast<uint32_t>(expert) / per;
    return r < world - 1 ? r : world - 1;
}

__global__ void cft_tick_kernel(int* epoch) {
    if (threadIdx.x == 0) {
        deep_ep::atomic_add_release_sys_global(epoch, 1);
    }
}

__global__ void cft_ag_push_kernel(const __nv_bfloat16* __restrict__ x,
                                   const int64_t* __restrict__ topk_idx,
                                   const float* __restrict__ topk_weights, void* const* peer_ptrs,
                                   uint64_t stage_off, uint32_t rank, uint32_t world,
                                   uint32_t hidden, uint32_t topk, uint32_t n_expert,
                                   CftCountedLayout lay) {
    const uint32_t dst = blockIdx.x;
    if (dst >= world) return;
    uint8_t* own = static_cast<uint8_t*>(peer_ptrs[rank]) + stage_off;
    uint8_t* remote = static_cast<uint8_t*>(peer_ptrs[dst]) + stage_off;
    const uint32_t epoch = cft_epoch_of(own, lay);
    if (epoch == 0) {
        if (threadIdx.x == 0) printf("cft push: rank %u epoch 0 (tick missing)\n", rank);
        deep_ep::trap();
        return;
    }
    const uint32_t bank = epoch & 1u;

    if (dst == 0 && threadIdx.x < world) {
        uint32_t count = 0;
        for (uint32_t j = 0; j < topk; ++j) {
            const int64_t e = topk_idx[j];
            if (e >= 0 && cft_dev_owner(e, n_expert, world) == threadIdx.x) ++count;
        }
        reinterpret_cast<uint32_t*>(own + lay.contrib_off)[threadIdx.x] = count;
    }

    /* Arm MY witness in this bank before any publication: a reader that observes
     * the sentinel keeps waiting instead of misreading the previous same-parity
     * witness as an arrival or as staleness (U-1). */
    if (threadIdx.x == 0) {
        cft_st_relaxed_u64(reinterpret_cast<uint64_t*>(remote + deep_ep_a1::cft_tag_off(
                                                                  lay, deep_ep_a1::CFT_PLANE_AG,
                                                                  bank, rank)),
                           deep_ep_a1::kCftSentinel);
    }

    uint8_t* hdr = remote + deep_ep_a1::cft_stage_row(lay, bank, rank);
    int4* dst4 = reinterpret_cast<int4*>(remote + lay.stage[bank].ag_x_off)
                 + static_cast<uint64_t>(rank) * (hidden / 8);
    const int4* src4 = reinterpret_cast<const int4*>(x);
    const uint32_t n4 = hidden / 8;
    int64_t* ids = reinterpret_cast<int64_t*>(remote + lay.stage[bank].ag_ids_off)
                   + static_cast<uint64_t>(rank) * topk;
    float* weights = reinterpret_cast<float*>(remote + lay.stage[bank].ag_w_off)
                     + static_cast<uint64_t>(rank) * topk;

    /* Poison prefill of exactly the range this block is about to write (F-1). */
    cft_poison_fill_u64(reinterpret_cast<uint64_t*>(dst4), static_cast<uint64_t>(hidden) / 4);
    cft_poison_fill_u64(reinterpret_cast<uint64_t*>(ids), topk);
    if (threadIdx.x < topk) {
        reinterpret_cast<uint32_t*>(weights)[threadIdx.x] =
            static_cast<uint32_t>(deep_ep_a1::kCftPoisonU64);
    }
    __syncthreads();

    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = src4[i];
    const uint32_t per = (n_expert / world) > 0 ? (n_expert / world) : 1;
    if (threadIdx.x < topk) {
        const int64_t e = topk_idx[threadIdx.x];
        const bool mine = e >= 0 && cft_dev_owner(e, n_expert, world) == dst;
        ids[threadIdx.x] = mine ? (e - static_cast<int64_t>(dst) * per) : -1;
        weights[threadIdx.x] = mine ? topk_weights[threadIdx.x] : 0.0f;
    }
    if (threadIdx.x == 0) {
        reinterpret_cast<uint64_t*>(hdr)[0] = deep_ep_a1::cft_hdr_epoch_word(epoch, bank);
        reinterpret_cast<uint64_t*>(hdr)[1] = deep_ep_a1::cft_hdr_src_word(rank, 0);
    }

    deep_ep::memory_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
        cft_publish(own, remote, lay, deep_ep_a1::CFT_PLANE_AG, bank, rank, dst, epoch,
                    deep_ep_a1::cft_ag_bytes_per_peer(hidden, topk));
    }
}

__global__ void cft_ag_fetch_kernel(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                                    uint32_t world, uint32_t hidden, uint32_t topk,
                                    __nv_bfloat16* __restrict__ recv_x,
                                    int64_t* __restrict__ recv_idx, float* __restrict__ recv_w,
                                    int32_t* __restrict__ recv_src, CftCountedLayout lay) {
    const uint32_t src = blockIdx.x;
    if (src >= world) return;
    uint8_t* own = static_cast<uint8_t*>(peer_ptrs[rank]) + stage_off;
    const uint32_t epoch = cft_epoch_of(own, lay);
    const uint32_t bank = epoch & 1u;
    const uint64_t nbytes = deep_ep_a1::cft_ag_bytes_per_peer(hidden, topk);
    uint64_t target = 0;
    if (threadIdx.x == 0) {
        const uint64_t base = cft_ld_relaxed_u64(reinterpret_cast<const uint64_t*>(
            own + deep_ep_a1::cft_baseline_off(lay, deep_ep_a1::CFT_PLANE_AG, src)));
        target = deep_ep_a1::cft_target(base, nbytes);
        /* I-2: the destination only reads counter slots; it never writes them. */
        (void)cft_wait_publish(own, lay, deep_ep_a1::CFT_PLANE_AG, bank, src, epoch, target,
                               rank, "all-gather row");
    }
    __syncthreads();

    const uint64_t* hdr = reinterpret_cast<const uint64_t*>(
        own + deep_ep_a1::cft_stage_row(lay, bank, src));
    const uint64_t hdr_epoch_word = hdr[0];
    const uint64_t hdr_src_word = hdr[1];
    if (threadIdx.x == 0) {
        if (deep_ep_a1::cft_hdr_epoch(hdr_epoch_word) != epoch
            || deep_ep_a1::cft_hdr_bank(hdr_epoch_word) != bank
            || deep_ep_a1::cft_hdr_src(hdr_src_word) != src) {
            cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_SLOT_MISMATCH, 1);
            printf("cft slot mismatch: rank %u src %u epoch %u hdr 0x%llx/0x%llx\n", rank, src,
                   epoch, static_cast<unsigned long long>(hdr_epoch_word),
                   static_cast<unsigned long long>(hdr_src_word));
            deep_ep::trap();
        }
        for (uint32_t j = 0; j < topk; ++j) {
            const uint64_t* ids_row = reinterpret_cast<const uint64_t*>(
                                          own + lay.stage[bank].ag_ids_off)
                                      + static_cast<uint64_t>(src) * topk;
            const uint32_t* w_row = reinterpret_cast<const uint32_t*>(own + lay.stage[bank].ag_w_off)
                                    + static_cast<uint64_t>(src) * topk;
            if (ids_row[j] == deep_ep_a1::kCftPoisonU64
                || w_row[j] == static_cast<uint32_t>(deep_ep_a1::kCftPoisonU64)) {
                cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_POISON_HITS, 1);
                printf("cft poison: rank %u sideband src %u j %u incomplete\n", rank, src, j);
                deep_ep::trap();
            }
        }
        cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_EPOCH, epoch);
        cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_BANK, bank);
    }

    const uint64_t* row = reinterpret_cast<const uint64_t*>(
        own + lay.stage[bank].ag_x_off + static_cast<uint64_t>(src) * hidden * 2);
    cft_check_poison(own, lay, row, static_cast<uint64_t>(hidden) / 4, rank, src, "ag row");

    const int4* src4 = reinterpret_cast<const int4*>(row);
    int4* dst4 = reinterpret_cast<int4*>(recv_x + static_cast<uint64_t>(src) * hidden);
    const uint32_t n4 = hidden / 8;
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = src4[i];
    if (threadIdx.x < topk) {
        recv_idx[static_cast<uint64_t>(src) * topk + threadIdx.x] =
            reinterpret_cast<const int64_t*>(own + lay.stage[bank].ag_ids_off)[static_cast<uint64_t>(src)
                                                                                   * topk
                                                                               + threadIdx.x];
        recv_w[static_cast<uint64_t>(src) * topk + threadIdx.x] =
            reinterpret_cast<const float*>(own + lay.stage[bank].ag_w_off)[static_cast<uint64_t>(src)
                                                                              * topk
                                                                          + threadIdx.x];
    }
    if (threadIdx.x == 0) {
        recv_src[src] = 0;
        /* I-5: the baseline advances only to a target that was observed complete. */
        cft_st_relaxed_u64(reinterpret_cast<uint64_t*>(
                               own + deep_ep_a1::cft_baseline_off(lay, deep_ep_a1::CFT_PLANE_AG, src)),
                           target);
    }
}

/* Combine leg: publish my partial row for every destination, wait for every peer
 * in my own region, then reduce in ascending source order with one fp32
 * accumulator (the upstream intranode.cu combine order). */
__global__ void cft_rs_push_reduce_kernel(void* const* peer_ptrs, uint64_t stage_off,
                                          uint32_t rank, uint32_t world, uint32_t hidden,
                                          const __nv_bfloat16* __restrict__ partial,
                                          __nv_bfloat16* __restrict__ out, CftCountedLayout lay) {
    uint8_t* own = static_cast<uint8_t*>(peer_ptrs[rank]) + stage_off;
    const uint32_t epoch = cft_epoch_of(own, lay);
    const uint32_t bank = epoch & 1u;
    const uint64_t nbytes = deep_ep_a1::cft_rs_bytes_per_peer(hidden);
    const uint32_t n4 = hidden / 8;

    /* Arm the RS witness of MY slot in every peer's current bank before any
     * publication, exactly like the AG leg (U-1). */
    if (threadIdx.x == 0) {
        for (uint32_t dst = 0; dst < world; ++dst) {
            uint8_t* remote = static_cast<uint8_t*>(peer_ptrs[dst]) + stage_off;
            cft_st_relaxed_u64(reinterpret_cast<uint64_t*>(
                                   remote + deep_ep_a1::cft_tag_off(lay, deep_ep_a1::CFT_PLANE_RS,
                                                                    bank, rank)),
                               deep_ep_a1::kCftSentinel);
        }
    }
    for (uint32_t dst = 0; dst < world; ++dst) {
        uint8_t* remote = static_cast<uint8_t*>(peer_ptrs[dst]) + stage_off;
        int4* dst4 = reinterpret_cast<int4*>(remote + lay.stage[bank].rs_off
                                             + static_cast<uint64_t>(rank) * hidden * 2);
        cft_poison_fill_u64(reinterpret_cast<uint64_t*>(dst4), static_cast<uint64_t>(hidden) / 4);
    }
    __syncthreads();
    for (uint32_t dst = 0; dst < world; ++dst) {
        uint8_t* remote = static_cast<uint8_t*>(peer_ptrs[dst]) + stage_off;
        const int4* src4 = reinterpret_cast<const int4*>(partial
                                                         + static_cast<uint64_t>(dst) * hidden);
        int4* dst4 = reinterpret_cast<int4*>(remote + lay.stage[bank].rs_off
                                             + static_cast<uint64_t>(rank) * hidden * 2);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) dst4[i] = src4[i];
        if (threadIdx.x == 0) {
            uint64_t* hdr = reinterpret_cast<uint64_t*>(
                remote + deep_ep_a1::cft_stage_rs_row(lay, bank, rank));
            hdr[0] = deep_ep_a1::cft_hdr_epoch_word(epoch, bank);
            hdr[1] = deep_ep_a1::cft_hdr_src_word(rank, 0);
        }
    }
    deep_ep::memory_fence();
    __syncthreads();
    if (threadIdx.x == 0) {
        for (uint32_t dst = 0; dst < world; ++dst) {
            uint8_t* remote = static_cast<uint8_t*>(peer_ptrs[dst]) + stage_off;
            cft_publish(own, remote, lay, deep_ep_a1::CFT_PLANE_RS, bank, rank, dst, epoch,
                        nbytes);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (uint32_t peer = 0; peer < world; ++peer) {
            const uint64_t base = cft_ld_relaxed_u64(reinterpret_cast<const uint64_t*>(
                own + deep_ep_a1::cft_baseline_off(lay, deep_ep_a1::CFT_PLANE_RS, peer)));
            const uint64_t target = deep_ep_a1::cft_target(base, nbytes);
            (void)cft_wait_publish(own, lay, deep_ep_a1::CFT_PLANE_RS, bank, peer, epoch, target,
                                   rank, "reduce-scatter partials");
        }
    }
    if (threadIdx.x == 0) {
        for (uint32_t peer = 0; peer < world; ++peer) {
            const uint64_t* h = reinterpret_cast<const uint64_t*>(
                own + deep_ep_a1::cft_stage_rs_row(lay, bank, peer));
            if (deep_ep_a1::cft_hdr_epoch(h[0]) != epoch || deep_ep_a1::cft_hdr_bank(h[0]) != bank
                || deep_ep_a1::cft_hdr_src(h[1]) != peer) {
                cft_stat_add(own, lay, deep_ep_a1::CFT_STAT_SLOT_MISMATCH, 1);
                printf("cft slot mismatch: rank %u rs src %u epoch %u\n", rank, peer, epoch);
                deep_ep::trap();
            }
        }
    }
    __syncthreads();

    for (uint32_t peer = 0; peer < world; ++peer) {
        const uint64_t* row = reinterpret_cast<const uint64_t*>(
            own + lay.stage[bank].rs_off + static_cast<uint64_t>(peer) * hidden * 2);
        cft_check_poison(own, lay, row, static_cast<uint64_t>(hidden) / 4, rank, peer, "rs row");
    }
    __syncthreads();

    const uint32_t* contrib = reinterpret_cast<const uint32_t*>(own + lay.contrib_off);
    const __nv_bfloat16* base[deep_ep_a1::kCftMaxWorld];
    uint32_t n_src = 0;
    for (uint32_t s = 0; s < world; ++s) {
        if (contrib[s] == 0) continue;
        base[n_src++] = reinterpret_cast<const __nv_bfloat16*>(
                            own + lay.stage[bank].rs_off + static_cast<uint64_t>(s) * hidden * 2)
                        + 0;
    }
    for (uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < n_src; ++s) acc += __bfloat162float(base[s][i]);
        out[i] = __float2bfloat16(acc);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (uint32_t peer = 0; peer < world; ++peer) {
            const uint64_t base_v = cft_ld_relaxed_u64(reinterpret_cast<const uint64_t*>(
                own + deep_ep_a1::cft_baseline_off(lay, deep_ep_a1::CFT_PLANE_RS, peer)));
            cft_st_relaxed_u64(reinterpret_cast<uint64_t*>(
                                   own + deep_ep_a1::cft_baseline_off(lay, deep_ep_a1::CFT_PLANE_RS,
                                                                      peer)),
                               deep_ep_a1::cft_target(base_v, nbytes));
        }
    }
}

} // namespace

extern "C" {

int deep_ep_cft_launch_tick(void* stage, uint64_t epoch_off, void* stream) {
    if (stage == nullptr) return 0;
    cft_tick_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<int*>(static_cast<uint8_t*>(stage) + epoch_off));
    return cudaGetLastError() == cudaSuccess;
}

int deep_ep_cft_launch_push(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                            uint32_t world, uint32_t hidden, uint32_t topk, uint32_t n_expert,
                            const void* x_bf16, const int64_t* topk_idx, const float* topk_weights,
                            CftCountedLayout lay, void* stream) {
    cft_ag_push_kernel<<<world, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), topk_idx, topk_weights, peer_ptrs,
        stage_off, rank, world, hidden, topk, n_expert, lay);
    return cudaGetLastError() == cudaSuccess;
}

int deep_ep_cft_launch_fetch(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                             uint32_t world, uint32_t hidden, uint32_t topk, void* recv_x_bf16,
                             int64_t* recv_idx, float* recv_w, int32_t* recv_src,
                             CftCountedLayout lay, void* stream) {
    cft_ag_fetch_kernel<<<world, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        peer_ptrs, stage_off, rank, world, hidden, topk,
        reinterpret_cast<__nv_bfloat16*>(recv_x_bf16), recv_idx, recv_w, recv_src, lay);
    return cudaGetLastError() == cudaSuccess;
}

int deep_ep_cft_launch_combine(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                               uint32_t world, uint32_t hidden, const void* partial_bf16,
                               void* out_bf16, CftCountedLayout lay, void* stream) {
    cft_rs_push_reduce_kernel<<<1, 1024, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        peer_ptrs, stage_off, rank, world, hidden,
        reinterpret_cast<const __nv_bfloat16*>(partial_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), lay);
    return cudaGetLastError() == cudaSuccess;
}

} // extern "C"
