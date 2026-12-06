#ifndef DEEP_EP_CFT_COUNTED_H
#define DEEP_EP_CFT_COUNTED_H
/* deep_ep_cft_counted.h -- Q1 sub-item (iv) P-B: counted-completion protocol.
 *
 * Route (chosen after the S0 survey): reference-then-write on
 * our own AgRs carrier (deep_ep_agrs.{h,cu}), NOT NVSHMEM. The protocol below is
 * the frozen P-B design:
 *   per-(dst,src) cumulative byte counter (uint64, 256 B stride, monotone, never
 *   cleared) + parity double bank + sentinel + release/acquire completion.
 *
 * References and why they are not portable (parent S1 requirement (b)):
 *   [REF-C2] DeepEP v1.2.1 internode_ll.cu:174/192/214/227/238 (software counter
 *            with a tag-encoded 3-state protocol + ld_acquire_global spin) and
 *            :11-27/742/750 (per-layer clean + consumption ACK). Referenced for
 *            the counter state machine and the reuse-safety idea. NOT portable:
 *            its transport is nvshmemi_ibgda_* (non-ABI internal API) + RDMA,
 *            not NVL P2P, and it requires NVSHMEM's symmetric heap.
 *   [REF-C3] TRT-LLM CFT ref-trt-llm-moeAlltoAllKernels.h:36-39 (256 B stride),
 *            :82-91 (per-(dst,src) byte counters, double bank, cumulative
 *            baseline), :144-148 (combine per-slot stride); .cu:1036-1128 and
 *            :2001-2049 (completion + baseline advance). Referenced for the
 *            counting semantics/stride/Baseline. NOT portable: the counted write
 *            is a fabric instruction (probe B3-T1: the whole fabric family is
 *            absent on both toolchains) and its relaxed.sys ordering is only
 *            valid for P-A (preparation E5-2/E5-7); P-B must release/acquire.
 *   [REF-C5] vLLM 0.29.0 csrc/custom_collective_common.cuh:164/172-179/203-228
 *            (st.release.sys.global.u32 + ld.acquire.sys.global.u32 + bounded
 *            peer-flag barrier). Referenced for the order primitives and the
 *            capture-safe peer pointer table. NOT portable: it is a rendezvous
 *            all-reduce barrier, not a counted completion.
 *
 * U-1 resolution (parent S1 requirement (c)): the reader is a four-state
 * machine, not a 0/1 flag (see CftWaitState). The sentinel is the "armed but
 * not yet published" state of the per-slot epoch witness; a published witness of
 * the WRONG parity is the deterministic stale/wrong-bank signal. See
 * cft_wait_state() below and the negative-case battery in deep_ep_cft_cpu_test.
 *
 * Pure arithmetic only: this header must stay includable by the CPU-only test
 * (no CUDA headers).
 *
 * English-only code.
 */
#include <cstddef>
#include <cstdint>
#include <cstdio>

/* The same pure arithmetic is used by the device kernels and by the CPU-only
 * test, so every inline function below carries both annotations. A plain host
 * compiler (no CUDA keywords) still parses the header. */
#ifdef __CUDACC__
#define CFT_HD __host__ __device__
#else
#define CFT_HD
#endif

namespace deep_ep_a1 {

/* Sentinel: the incoming bank slot has been armed for the current epoch but the
 * cumulative counter has not been published yet (TRT-LLM uses -1 for the same
 * state; the counter itself is never written with the sentinel because I-1 keeps
 * it monotone). */
constexpr uint64_t kCftSentinel = ~0ull;
/* Per-slot stride of the counter/tag/baseline/shadow arrays. TRT-LLM
 * kCftCounterStride = 256 B: spread the counters over L2 XBAR ports. [REF-C3] */
constexpr uint64_t kCftStrideBytes = 256;
/* Payload poison pattern: every payload byte range is prefilled with this u64 by
 * its writer before the real bytes are written, so a consumer that finds it in
 * its own row has proof that the payload did not fully arrive (F-1). */
constexpr uint64_t kCftPoisonU64 = 0xA5A5A5A5A5A5A5A5ull;
constexpr uint64_t kCftStrideU64 = kCftStrideBytes / sizeof(uint64_t);
constexpr uint32_t kCftMaxWorld = 8;

/* Reader state machine (U-1). exactly one state per observation. */
enum CftWaitState : uint32_t {
    CFT_WAIT_NOT_YET = 0,  /* virgin (0), armed (sentinel), or writer behind */
    CFT_WAIT_COMPLETE = 1, /* witness == epoch and bytes >= target */
    CFT_WAIT_STALE = 2,    /* witness has the WRONG parity / is from the future */
};

/* Observable counters (O-1..O-8/O-11 of the preparation document). All are u64
 * slots in one device array; the CPU model uses the same indices. */
enum CftStat : uint32_t {
    CFT_STAT_CTR_SHORT = 0,     /* (d,s) whose counter stayed < target */
    CFT_STAT_POISON_HITS = 1,   /* consumed rows still carrying poison / bad CRC */
    CFT_STAT_STALE_HITS = 2,    /* wrong-parity witness observations */
    CFT_STAT_SLOT_MISMATCH = 3, /* row header did not match the expected (src, epoch) */
    CFT_STAT_TIMEOUT_HITS = 4,  /* bounded spins that expired (always followed by trap) */
    CFT_STAT_POLL_ARRIVED = 5,  /* poll iterations that saw COMPLETE */
    CFT_STAT_POLL_BEHIND = 6,   /* poll iterations that saw virgin/same-parity-older */
    CFT_STAT_POLL_SENTINEL = 7, /* poll iterations that saw the armed sentinel */
    CFT_STAT_POLL_STALE = 8,    /* poll iterations that saw STALE */
    CFT_STAT_POLL_TIMEOUT = 9,  /* poll iterations that hit the clock64 budget */
    CFT_STAT_POLL_TOTAL = 10,   /* every poll iteration (identity: 5+6+7+8+9) */
    CFT_STAT_CTR_PUB_N = 11,    /* counter publications (must be 1 per (d,s,layer)) */
    CFT_STAT_CTR_PUB_BYTES = 12,/* bytes published in total */
    CFT_STAT_EPOCH = 13,        /* epoch observed by the last consumer */
    CFT_STAT_BANK = 14,         /* bank observed by the last consumer */
    CFT_STAT_COUNT = 15
};

/* One payload bank (M-1: the AgRs single staging set is duplicated into two
 * banks selected by epoch & 1, as required by invariant I-9). */
struct CftStage {
    uint64_t hdr_off;    /* u64[2][world]: AG row header {epoch|bank, src|reserved} */
    uint64_t ag_x_off;   /* bf16[world][hidden] */
    uint64_t ag_ids_off; /* int64[world][topk] */
    uint64_t ag_w_off;   /* f32[world][topk] */
    uint64_t rs_hdr_off; /* u64[2][world]: RS row header, same layout as hdr_off */
    uint64_t rs_off;     /* bf16[world][hidden] */
};

/* One rank's counted-completion block, appended at the tail of its NVL region
 * exactly like the AgRs staging block (R-1: no new IPC, no new handle). */
struct CftCountedLayout {
    uint32_t world;
    uint32_t hidden;
    uint32_t topk;
    uint64_t epoch_off;    /* u32: local monotone epoch (one per layer) */
    uint64_t contrib_off;  /* u32[world]: per-source contribution count of MY token */
    uint64_t stats_off;    /* u64[CFT_STAT_COUNT] */
    uint64_t stage_off;    /* first byte of payload bank 0 */
    uint64_t stage_bytes;  /* bytes of one payload bank (bank stride) */
    CftStage stage[2];
    uint64_t ctr_off;      /* u64[2 legs][2 banks][world] cumulative bytes */
    uint64_t tag_off;      /* u64[2 legs][2 banks][world] epoch witness */
    uint64_t baseline_off; /* u64[2 legs][world] consumed-so-far (dest-private) */
    uint64_t shadow_off;   /* u64[2 legs][world] source-private publish shadow */
    uint64_t total_bytes;
};

/* The dispatch leg (all-gather rows) and the combine leg (reduce-scatter
 * partials) keep SEPARATE counter planes: TRT-LLM also has two sets
 * (le_dispatch_counters in .h:82-85 and combine_counters in .h:144-148), and a
 * shared plane would make the two baselines of one layer ambiguous. */
enum CftPlane : uint32_t { CFT_PLANE_AG = 0, CFT_PLANE_RS = 1 };

CFT_HD inline uint64_t cft_align16(uint64_t value) { return (value + 15ull) / 16ull * 16ull; }
CFT_HD inline uint64_t cft_align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1ull) / alignment * alignment;
}

/* Pure layout computation; performs no allocation and touches no device. */
CFT_HD inline CftCountedLayout cft_layout(uint32_t world, uint32_t hidden, uint32_t topk) {
    CftCountedLayout l = {};
    l.world = world;
    l.hidden = hidden;
    l.topk = topk;
    l.epoch_off = 0;
    l.contrib_off = 4;
    l.stats_off = cft_align16(4ull + 4ull * world);
    const uint64_t stats_bytes = 8ull * CFT_STAT_COUNT;
    const uint64_t hdr_bytes = 16ull * world;  /* one AG header row per source ... */
    const uint64_t rs_hdr_bytes = 16ull * world; /* ... and one RS header row per source */
    const uint64_t ag_x_bytes = 2ull * world * hidden;
    const uint64_t ag_ids_bytes = 8ull * world * topk;
    const uint64_t ag_w_bytes = 4ull * world * topk;
    const uint64_t rs_bytes = 2ull * world * hidden;
    l.stage_bytes = cft_align16(hdr_bytes + ag_x_bytes + ag_ids_bytes + ag_w_bytes + rs_hdr_bytes
                                + rs_bytes);
    l.stage_off = cft_align16(l.stats_off + stats_bytes);
    for (uint32_t b = 0; b < 2; ++b) {
        uint64_t o = l.stage_off + b * l.stage_bytes;
        l.stage[b].hdr_off = o;
        o += hdr_bytes;
        l.stage[b].ag_x_off = o;
        o += ag_x_bytes;
        l.stage[b].ag_ids_off = o;
        o += ag_ids_bytes;
        l.stage[b].ag_w_off = o;
        o += ag_w_bytes;
        l.stage[b].rs_hdr_off = o;
        o += rs_hdr_bytes;
        l.stage[b].rs_off = o;
    }
    /* The counter plane must sit on the slot stride so that every slot is
     * stride-aligned (TRT-LLM kCftCounterStride discipline, REF-C3). */
    l.ctr_off = cft_align_up(l.stage_off + 2ull * l.stage_bytes, kCftStrideBytes);
    l.tag_off = l.ctr_off + 4ull * world * kCftStrideBytes;
    l.baseline_off = l.tag_off + 4ull * world * kCftStrideBytes;
    l.shadow_off = l.baseline_off + 2ull * world * kCftStrideBytes;
    l.total_bytes = l.shadow_off + 2ull * world * kCftStrideBytes;
    return l;
}

CFT_HD inline uint64_t cft_plane_slot(const CftCountedLayout& l, uint32_t plane, uint32_t bank,
                               uint32_t src) {
    return (static_cast<uint64_t>(plane) * 2ull + bank) * l.world + src;
}
CFT_HD inline uint64_t cft_ctr_off(const CftCountedLayout& l, uint32_t plane, uint32_t bank,
                            uint32_t src) {
    return l.ctr_off + cft_plane_slot(l, plane, bank, src) * kCftStrideBytes;
}
CFT_HD inline uint64_t cft_tag_off(const CftCountedLayout& l, uint32_t plane, uint32_t bank,
                            uint32_t src) {
    return l.tag_off + cft_plane_slot(l, plane, bank, src) * kCftStrideBytes;
}
CFT_HD inline uint64_t cft_baseline_off(const CftCountedLayout& l, uint32_t plane, uint32_t src) {
    return l.baseline_off + (static_cast<uint64_t>(plane) * l.world + src) * kCftStrideBytes;
}
CFT_HD inline uint64_t cft_shadow_off(const CftCountedLayout& l, uint32_t plane, uint32_t dst) {
    return l.shadow_off + (static_cast<uint64_t>(plane) * l.world + dst) * kCftStrideBytes;
}
CFT_HD inline uint64_t cft_stage_row(const CftCountedLayout& l, uint32_t bank, uint32_t src) {
    return l.stage[bank].hdr_off + 16ull * src;
}
CFT_HD inline uint64_t cft_stage_rs_row(const CftCountedLayout& l, uint32_t bank, uint32_t src) {
    return l.stage[bank].rs_hdr_off + 16ull * src;
}

/* I-5: the expected cumulative value is the consumed baseline plus this layer's
 * byte count. Saturating add so a corrupt baseline fails loudly instead of
 * silently wrapping. */
CFT_HD inline uint64_t cft_target(uint64_t baseline, uint64_t nbytes) {
    if (baseline > kCftSentinel - nbytes) return kCftSentinel;
    return baseline + nbytes;
}

/* S2-3 caliber (a measured run): the counters are CUMULATIVE since
 * buffer create and each slot's baseline is advanced IN PLACE once its target was
 * observed complete (I-5). Reading the baseline at render time and adding N again
 * therefore yields the NEXT epoch's target, which made every (leg, source) slot
 * read short by exactly one epoch (short == 2 * world on a fully completed run:
 * world=2 read 4, world=8 read 16). The target of the RENDERED state is the
 * cumulative value a slot must have reached for the epochs already executed:
 * epochs * bytes_per_peer, saturating so a corrupt epoch counter fails loud. */
CFT_HD inline uint64_t cft_epochs_target(uint64_t epochs, uint64_t nbytes) {
    if (nbytes == 0) return 0;
    if (epochs > kCftSentinel / nbytes) return kCftSentinel;
    return epochs * nbytes;
}

/* U-1: the four-state reader classification. tag is the acquired epoch witness,
 * bytes the cumulative counter value, epoch this rank's current epoch, target
 * the expected cumulative value (baseline + N). */
CFT_HD inline CftWaitState cft_wait_state(uint64_t tag, uint64_t bytes, uint64_t epoch,
                                   uint64_t target) {
    if (tag == epoch) {
        return bytes >= target ? CFT_WAIT_COMPLETE : CFT_WAIT_NOT_YET;
    }
    if (tag == kCftSentinel || tag == 0) return CFT_WAIT_NOT_YET;
    /* A witness of the same parity that is older than my epoch means the writer
     * has not reached this bank yet (it is behind, not corrupt). */
    if (tag < epoch && ((tag ^ epoch) & 1ull) == 0) return CFT_WAIT_NOT_YET;
    /* Anything else: the wrong bank (opposite parity) or a future epoch. This is
     * the deterministic wrong-bank / epoch-desync detector. */
    return CFT_WAIT_STALE;
}

/* I-11: slot formula. The same (dst, src, token) must be reconstructible by the
 * reader; the stride is the STABLE max-token count, never the runtime token
 * count (TRT-LLM .h:148). */
CFT_HD inline uint64_t cft_slot_linear(uint32_t dst, uint32_t src, uint32_t token,
                                uint32_t max_tokens) {
    return (static_cast<uint64_t>(dst) * kCftMaxWorld + src) * max_tokens + token;
}

/* I-11: launch-time dimension assertions (F-5). Returns 0 when every dimension
 * matches, otherwise a bitmask; cft_dims_error() names the first failure for the
 * fail-loud message. */
enum CftDimError : uint32_t {
    CFT_DIM_OK = 0,
    CFT_DIM_WORLD = 1u << 0,
    CFT_DIM_STRIDE = 1u << 1,
    CFT_DIM_SLOT_BYTES = 1u << 2,
    CFT_DIM_MAX_TOKENS = 1u << 3,
    CFT_DIM_TOPOLOGY = 1u << 4,
};
CFT_HD inline uint32_t cft_check_dims(uint32_t world, uint32_t max_tokens, uint64_t counter_ep_stride,
                               uint64_t slot_bytes, uint64_t bytes_per_token,
                               uint32_t n_expert, uint32_t experts_per_rank) {
    uint32_t bad = CFT_DIM_OK;
    if (world != 2 && world != 4 && world != 8) bad |= CFT_DIM_WORLD;
    if (counter_ep_stride != max_tokens) bad |= CFT_DIM_STRIDE;
    if (slot_bytes != bytes_per_token) bad |= CFT_DIM_SLOT_BYTES;
    if (max_tokens == 0) bad |= CFT_DIM_MAX_TOKENS;
    if (experts_per_rank == 0 || n_expert != experts_per_rank * world) bad |= CFT_DIM_TOPOLOGY;
    return bad;
}
CFT_HD inline const char* cft_dims_error(uint32_t bad) {
    if (bad & CFT_DIM_WORLD) return "cft_layout_assert: world not in {2,4,8}";
    if (bad & CFT_DIM_STRIDE) return "cft_layout_assert: counter_ep_stride != max_tokens";
    if (bad & CFT_DIM_SLOT_BYTES) return "cft_layout_assert: slot_bytes != bytes_per_token";
    if (bad & CFT_DIM_MAX_TOKENS) return "cft_layout_assert: max_tokens == 0";
    if (bad & CFT_DIM_TOPOLOGY) return "cft_layout_assert: n_expert != experts_per_rank * world";
    return "cft_layout_assert: ok";
}

/* Phase selection (I-13): the counted carrier is armed for the R=1 decode call
 * only, exactly like the AgRs phase table. Unset (default) never enters the new
 * carrier, and no width other than 1 token is ever routed into it. */
CFT_HD inline bool cft_counted_phase_is_decode(bool counted_armed, int32_t num_tokens) {
    return counted_armed && num_tokens == 1;
}
CFT_HD inline int32_t cft_counted_phase_code(bool counted_armed, int32_t num_tokens) {
    return cft_counted_phase_is_decode(counted_armed, num_tokens) ? 2 : 0;
}

/* Row header written by the payload producer and checked by the consumer
 * (F-3/F-5): word 0 = (epoch << 32) | bank, word 1 = (src_rank << 32) | checksum. */
CFT_HD inline uint64_t cft_hdr_epoch_word(uint32_t epoch, uint32_t bank) {
    return (static_cast<uint64_t>(epoch) << 32) | bank;
}
CFT_HD inline uint64_t cft_hdr_src_word(uint32_t src_rank, uint32_t checksum) {
    return (static_cast<uint64_t>(src_rank) << 32) | checksum;
}
CFT_HD inline uint32_t cft_hdr_epoch(uint64_t word) { return static_cast<uint32_t>(word >> 32); }
CFT_HD inline uint32_t cft_hdr_bank(uint64_t word) { return static_cast<uint32_t>(word & 0xffffffffu); }
CFT_HD inline uint32_t cft_hdr_src(uint64_t word) { return static_cast<uint32_t>(word >> 32); }
CFT_HD inline uint32_t cft_hdr_checksum(uint64_t word) { return static_cast<uint32_t>(word & 0xffffffffu); }

/* ---- S2-2 counter producer: one POD snapshot + the frozen KV rendering ----
 *
 * The C ABI fills this from the device region (one D2H per field) and renders
 * it with cft_format_kv(); the payload reads those KV lines and the analyzer
 * evaluates the four criteria from them. The rendering is the single source of
 * truth for the column names and units (byte counters in bytes, everything else
 * unitless), so writer and reader cannot drift. */
struct CftSnapshot {
    uint64_t stats[CFT_STAT_COUNT];
    uint32_t world;
    uint32_t pad;
    uint64_t epoch;
    uint64_t bank;
    uint64_t ctr_ag[kCftMaxWorld];    /* O-1 AG leg, current bank, per source */
    uint64_t expect_ag[kCftMaxWorld]; /* O-2 AG leg: baseline + N per source */
    uint64_t tag_ag[kCftMaxWorld];    /* epoch witness AG leg, current bank */
    uint64_t ctr_rs[kCftMaxWorld];    /* O-1 RS leg (combine) */
    uint64_t expect_rs[kCftMaxWorld]; /* O-2 RS leg */
    uint64_t tag_rs[kCftMaxWorld];
};

/* O-3: number of (leg, source) slots still below their expected value. */
inline uint64_t cft_snapshot_short(const CftSnapshot& s) {
    uint64_t short_count = 0;
    for (uint32_t src = 0; src < s.world && src < kCftMaxWorld; ++src) {
        if (s.ctr_ag[src] < s.expect_ag[src]) ++short_count;
        if (s.ctr_rs[src] < s.expect_rs[src]) ++short_count;
    }
    return short_count;
}

/* Frozen KV rendering, one line per observable, no trailing newline. Returns
 * the number of bytes written excluding the NUL, or -1 when the output does not
 * fit: a truncated block must never reach segments.tsv (fail loud). */
inline int cft_format_kv(const CftSnapshot& s, char* out, size_t capacity) {
    size_t used = 0;
    int n = 0;
    if (out == nullptr || capacity == 0) return -1;
#define CFT_KV_APPEND(...)                                                           \
    do {                                                                             \
        n = snprintf(out + used, capacity - used, __VA_ARGS__);                      \
        if (n < 0 || static_cast<size_t>(n) >= capacity - used) return -1;           \
        used += static_cast<size_t>(n);                                              \
    } while (0)
    CFT_KV_APPEND("ep_ctr_snapshot=ag:");
    for (uint32_t src = 0; src < s.world && src < kCftMaxWorld; ++src) {
        CFT_KV_APPEND("%s%llu", src == 0 ? "" : ",", (unsigned long long)s.ctr_ag[src]);
    }
    CFT_KV_APPEND("|rs:");
    for (uint32_t src = 0; src < s.world && src < kCftMaxWorld; ++src) {
        CFT_KV_APPEND("%s%llu", src == 0 ? "" : ",", (unsigned long long)s.ctr_rs[src]);
    }
    CFT_KV_APPEND("\nep_ctr_expect=ag:");
    for (uint32_t src = 0; src < s.world && src < kCftMaxWorld; ++src) {
        CFT_KV_APPEND("%s%llu", src == 0 ? "" : ",", (unsigned long long)s.expect_ag[src]);
    }
    CFT_KV_APPEND("|rs:");
    for (uint32_t src = 0; src < s.world && src < kCftMaxWorld; ++src) {
        CFT_KV_APPEND("%s%llu", src == 0 ? "" : ",", (unsigned long long)s.expect_rs[src]);
    }
    /* The caliber is part of the frozen block: a reader must never have to guess
     * which expectation the counters were compared against. */
    CFT_KV_APPEND("\nep_ctr_expect_basis=epochs_x_bytes_per_peer_cumulative");
    CFT_KV_APPEND("\nep_ctr_short_basis=leg_src_slots_below_expect");
    CFT_KV_APPEND("\nep_tag_snapshot=ag:");
    for (uint32_t src = 0; src < s.world && src < kCftMaxWorld; ++src) {
        CFT_KV_APPEND("%s%llu", src == 0 ? "" : ",", (unsigned long long)s.tag_ag[src]);
    }
    CFT_KV_APPEND("|rs:");
    for (uint32_t src = 0; src < s.world && src < kCftMaxWorld; ++src) {
        CFT_KV_APPEND("%s%llu", src == 0 ? "" : ",", (unsigned long long)s.tag_rs[src]);
    }
    CFT_KV_APPEND("\nep_ctr_short=%llu", (unsigned long long)cft_snapshot_short(s));
    CFT_KV_APPEND("\nep_payload_poison_hits=%llu",
                  (unsigned long long)s.stats[CFT_STAT_POISON_HITS]);
    CFT_KV_APPEND("\nep_stale_hits=%llu", (unsigned long long)s.stats[CFT_STAT_STALE_HITS]);
    CFT_KV_APPEND("\nep_slot_mismatch=%llu", (unsigned long long)s.stats[CFT_STAT_SLOT_MISMATCH]);
    CFT_KV_APPEND("\nep_poll_reason=arrived:%llu,behind:%llu,sentinel:%llu,stale:%llu,timeout:%llu",
                  (unsigned long long)s.stats[CFT_STAT_POLL_ARRIVED],
                  (unsigned long long)s.stats[CFT_STAT_POLL_BEHIND],
                  (unsigned long long)s.stats[CFT_STAT_POLL_SENTINEL],
                  (unsigned long long)s.stats[CFT_STAT_POLL_STALE],
                  (unsigned long long)s.stats[CFT_STAT_POLL_TIMEOUT]);
    CFT_KV_APPEND("\nep_epoch=%llu", (unsigned long long)s.epoch);
    CFT_KV_APPEND("\nep_bank=%llu", (unsigned long long)s.bank);
    CFT_KV_APPEND("\nep_ctr_pub_n=%llu", (unsigned long long)s.stats[CFT_STAT_CTR_PUB_N]);
    CFT_KV_APPEND("\nep_ctr_pub_bytes=%llu",
                  (unsigned long long)s.stats[CFT_STAT_CTR_PUB_BYTES]);
#undef CFT_KV_APPEND
    return static_cast<int>(used);
}

/* ---- S2-3 dual-run launch census ----------------------------------------
 *
 * Criterion 4 (cft_no_fallback) must be decided by the kernels that really
 * ran, not by the switch that was set: a buffer whose counted carrier is armed
 * still takes the vendored DeepEP path for any width != 1 (cft_counted_phase_
 * is_decode above). The C ABI therefore bumps one counter per launch site and
 * the census is rendered as the arm's kernel-name set. The names are the
 * device symbols of libdeep_ep_cabi.so (nm -D / cuobjdump -symbols), so the
 * rendered set can be checked against the binary itself. Host-side arithmetic
 * only: the census never enters the device region, the flag word or the peer
 * handshake, so a default-off run stays bit-identical. */
enum CftLaunchKind : uint32_t {
    CFT_LAUNCH_UPSTREAM_DISPATCH = 0, /* deep_ep::intranode::dispatch */
    CFT_LAUNCH_UPSTREAM_COMBINE = 1,  /* deep_ep::intranode::combine */
    CFT_LAUNCH_CFT_TICK = 2,          /* cft_tick_kernel */
    CFT_LAUNCH_CFT_PUSH = 3,          /* cft_ag_push_kernel */
    CFT_LAUNCH_CFT_FETCH = 4,         /* cft_ag_fetch_kernel */
    CFT_LAUNCH_CFT_COMBINE = 5,       /* cft_rs_push_reduce_kernel */
    CFT_LAUNCH_KIND_COUNT = 6
};

/* The symbol name of one launch kind; nullptr for a kind outside the enum (the
 * renderer refuses it instead of skipping a row). */
inline const char* cft_launch_kind_name(uint32_t kind) {
    switch (kind) {
        case CFT_LAUNCH_UPSTREAM_DISPATCH: return "deep_ep::intranode::dispatch";
        case CFT_LAUNCH_UPSTREAM_COMBINE: return "deep_ep::intranode::combine";
        case CFT_LAUNCH_CFT_TICK: return "cft_tick_kernel";
        case CFT_LAUNCH_CFT_PUSH: return "cft_ag_push_kernel";
        case CFT_LAUNCH_CFT_FETCH: return "cft_ag_fetch_kernel";
        case CFT_LAUNCH_CFT_COMBINE: return "cft_rs_push_reduce_kernel";
        default: return nullptr;
    }
}

/* Frozen census rendering: "name:count,name:count" over the non-zero kinds in
 * kind order, no trailing newline. Returns the byte count excluding the NUL, 0
 * when nothing launched, or -1 when the output does not fit / a kind outside
 * the enum is set (a truncated or unknown carrier set must never be reported). */
inline int cft_kernel_names(const uint32_t* census, size_t n, char* out, size_t capacity) {
    if (census == nullptr || out == nullptr || capacity == 0) return -1;
    size_t used = 0;
    int written = 0;
    out[0] = '\0';
    for (size_t k = 0; k < n && k < static_cast<size_t>(CFT_LAUNCH_KIND_COUNT); ++k) {
        if (census[k] == 0) continue;
        const char* name = cft_launch_kind_name(static_cast<uint32_t>(k));
        if (name == nullptr) return -1;
        const int m = snprintf(out + used, capacity - used, "%s%s:%u", written ? "," : "", name,
                               static_cast<unsigned>(census[k]));
        if (m < 0 || static_cast<size_t>(m) >= capacity - used) return -1;
        used += static_cast<size_t>(m);
        ++written;
    }
    return static_cast<int>(used);
}

/* Bytes the source pushes for one (dst,src) of one leg: AG rows carry the bf16
 * hidden row plus the ids/weights sideband; RS rows carry the bf16 partial row.
 * The 16 B row header is NOT counted (it is written before the fence and is
 * verified by the consumer as the epoch witness of the payload). */
CFT_HD inline uint64_t cft_ag_bytes_per_peer(uint32_t hidden, uint32_t topk) {
    return 2ull * hidden + 12ull * topk;
}
CFT_HD inline uint64_t cft_rs_bytes_per_peer(uint32_t hidden) { return 2ull * hidden; }

/* FNV-1a over one payload row; both sides compute it, the consumer compares. */
CFT_HD inline uint32_t cft_row_checksum(const void* data, uint64_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t h = 2166136261u;
    for (uint64_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

} // namespace deep_ep_a1

/* Launch surface used by the C ABI (deep_ep_cabi.cpp). Every entry enqueues
 * exactly one kernel on the caller's stream and performs no host synchronisation,
 * so it stays legal inside a CUDA graph capture region. Only called when the
 * IG_EP_CFT_COUNTED switch is armed (default off; see deep_ep_cabi.cpp). */
extern "C" {
/* One-thread epoch tick (single source of the epoch, I-12). */
int deep_ep_cft_launch_tick(void* stage, uint64_t epoch_off, void* stream);
/* Arm the current bank's witnesses, write this rank's AG payload row into every
 * peer's bank, then release-publish the cumulative counter and the witness. */
int deep_ep_cft_launch_push(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                            uint32_t world, uint32_t hidden, uint32_t topk, uint32_t n_expert,
                            const void* x_bf16, const int64_t* topk_idx, const float* topk_weights,
                            deep_ep_a1::CftCountedLayout layout, void* stream);
/* Wait for every peer's witness+counter, then copy the row into the engine's
 * receive buffers, checking the row header and the poison residue. */
int deep_ep_cft_launch_fetch(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                             uint32_t world, uint32_t hidden, uint32_t topk,
                             void* recv_x_bf16, int64_t* recv_idx, float* recv_w,
                             int32_t* recv_src, deep_ep_a1::CftCountedLayout layout,
                             void* stream);
/* Publish this rank's partial rows, wait for every peer, then reduce the own
 * token row in ascending source rank order (the upstream combine order). */
int deep_ep_cft_launch_combine(void* const* peer_ptrs, uint64_t stage_off, uint32_t rank,
                               uint32_t world, uint32_t hidden, const void* partial_bf16,
                               void* out_bf16, deep_ep_a1::CftCountedLayout layout, void* stream);
}

#endif /* DEEP_EP_CFT_COUNTED_H */
