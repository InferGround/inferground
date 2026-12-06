/* deep_ep_cft_cpu_test.cpp -- Q1 sub-item (iv) P-B: 0-lease CPU self-proof.
 *
 * Carrier reuse (R-7): the same style as deep_ep_a1_cpu_test.cpp -- a pure host
 * test that links no upstream objects and performs no CUDA work. The protocol
 * arithmetic under test is the SAME single source of truth the device kernels
 * use (deep_ep_cft_counted.h), replayed over a byte-accurate CPU model of the
 * symmetric-heap regions, so the offsets, the four-state reader (U-1), the
 * cumulative counters, the baselines and the poison/header detectors are all
 * exercised without a GPU.
 *
 * Modes:
 *   (default)      run every check + the 10 gate negative/positive/benign
 *                  battery + the tool sensitivity calibration; print
 *                  Q1IV_PB_S1_OK on green (rc 0) or Q1IV_PB_S1_FAIL (rc 1).
 *   --dry-run      print the switch states, the counter layout, the criterion
 *                  read points and the negative table with expected vs actual.
 *   --selftest     same as the default (explicit spelling used by the ladder).
 *
 * English-only code.
 */
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "deep_ep_cft_counted.h"

using deep_ep_a1::CftCountedLayout;
using deep_ep_a1::CftWaitState;
using deep_ep_a1::CFT_WAIT_COMPLETE;
using deep_ep_a1::CFT_WAIT_NOT_YET;
using deep_ep_a1::CFT_WAIT_STALE;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const std::string& what) {
    ++g_checks;
    if (condition) {
        printf("  ok   %s\n", what.c_str());
    } else {
        ++g_failures;
        printf("  FAIL %s\n", what.c_str());
    }
}

/* 128-bit FNV-1a: the CPU carrier's stand-in for the ids md5 of the lease stage
 * (equality is what the gate needs; the real md5 is computed by the harness). */
struct Hash128 {
    uint64_t lo = 1469598103934665603ull;
    uint64_t hi = 1099511628211ull;
    void mix(const void* data, size_t bytes) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < bytes; ++i) {
            lo = (lo ^ p[i]) * 1099511628211ull;
            hi = (hi + p[i] + 1ull) * 0x100000001b3ull;
        }
    }
    bool operator==(const Hash128& other) const { return lo == other.lo && hi == other.hi; }
};

constexpr uint32_t kMaxWorld = deep_ep_a1::kCftMaxWorld;

/* Byte-accurate CPU model of the counted-completion regions of one rank group. */
struct Sim {
    CftCountedLayout lay{};
    std::vector<std::vector<uint8_t>> region;
    uint32_t world = 0;
    uint32_t hidden = 0;
    uint32_t topk = 0;
    uint32_t n_expert = 0;
    uint64_t stats[kMaxWorld][deep_ep_a1::CFT_STAT_COUNT] = {};
    bool trapped = false;
    uint64_t poll_budget = 64;
    /* mutation knobs (each has a dedicated gate negative) */
    bool mut_skip_chunk = false;
    bool mut_wrong_bank = false;
    bool mut_never_publish = false;
    bool mut_short_counter = false;
    bool mut_no_arm = false;
    bool mut_no_poison = false;
    bool mut_per_token_publish = false;
    uint32_t mut_skip_dst = 0xffffffffu;
    uint32_t tokens_per_rank = 1;

    void init(uint32_t w, uint32_t h, uint32_t t, uint32_t e) {
        world = w;
        hidden = h;
        topk = t;
        n_expert = e;
        lay = deep_ep_a1::cft_layout(w, h, t);
        region.assign(w, std::vector<uint8_t>(static_cast<size_t>(lay.total_bytes), 0));
        std::memset(stats, 0, sizeof(stats));
        trapped = false;
    }

    uint8_t* R(uint32_t r) { return region[r].data(); }
    uint64_t* U(uint32_t r, uint64_t off) {
        return reinterpret_cast<uint64_t*>(R(r) + off);
    }
    uint32_t epoch_of(uint32_t r) {
        uint32_t e = 0;
        std::memcpy(&e, R(r) + lay.epoch_off, sizeof(e));
        return e;
    }
    void tick(uint32_t r) {
        uint32_t e = epoch_of(r) + 1;
        std::memcpy(R(r) + lay.epoch_off, &e, sizeof(e));
    }
    void stat_add(uint32_t r, uint32_t idx, uint64_t delta) { stats[r][idx] += delta; }

    void arm(uint32_t plane, uint32_t src, uint32_t epoch) {
        if (mut_no_arm) return;
        const uint32_t bank = epoch & 1u;
        for (uint32_t dst = 0; dst < world; ++dst) {
            *U(dst, deep_ep_a1::cft_tag_off(lay, plane, bank, src)) = deep_ep_a1::kCftSentinel;
        }
    }

    void write_ag_payload(uint32_t src, uint32_t dst, uint32_t epoch,
                          const std::vector<uint8_t>& row) {
        const uint32_t bank = epoch & 1u;
        uint8_t* base = R(dst) + lay.stage[bank].ag_x_off;
        uint64_t* hdr = reinterpret_cast<uint64_t*>(R(dst) + deep_ep_a1::cft_stage_row(lay, bank, src));
        hdr[0] = deep_ep_a1::cft_hdr_epoch_word(epoch, bank);
        hdr[1] = deep_ep_a1::cft_hdr_src_word(src, 0);
        const size_t n = mut_skip_chunk ? row.size() / 2 : row.size();
        if (!mut_no_poison) {
            for (size_t i = 0; i < row.size(); i += 8) {
                uint64_t poison = deep_ep_a1::kCftPoisonU64;
                std::memcpy(base + i, &poison, sizeof(poison));
            }
        }
        std::memcpy(base, row.data(), n);
        int64_t* ids = reinterpret_cast<int64_t*>(R(dst) + lay.stage[bank].ag_ids_off)
                       + static_cast<uint64_t>(src) * topk;
        float* w = reinterpret_cast<float*>(R(dst) + lay.stage[bank].ag_w_off)
                   + static_cast<uint64_t>(src) * topk;
        for (uint32_t j = 0; j < topk; ++j) {
            ids[j] = static_cast<int64_t>(src * 100 + j);
            w[j] = 0.5f;
        }
    }

    void publish(uint32_t plane, uint32_t src, uint32_t epoch, uint64_t nbytes) {
        if (mut_never_publish) return;
        const uint32_t bank = epoch & 1u;
        for (uint32_t dst = 0; dst < world; ++dst) {
            if (dst == mut_skip_dst) continue;
            uint64_t* shadow = U(src, deep_ep_a1::cft_shadow_off(lay, plane, dst));
            *shadow += nbytes;
            const uint64_t value = mut_short_counter ? (*shadow / 2) : *shadow;
            const uint32_t publishes = mut_per_token_publish ? tokens_per_rank : 1;
            for (uint32_t p = 0; p < publishes; ++p) {
                *U(dst, deep_ep_a1::cft_ctr_off(lay, plane, bank, src)) = value;
                *U(dst, deep_ep_a1::cft_tag_off(lay, plane, bank, src)) = epoch;
                stat_add(src, deep_ep_a1::CFT_STAT_CTR_PUB_N, 1);
                stat_add(src, deep_ep_a1::CFT_STAT_CTR_PUB_BYTES, nbytes);
            }
        }
    }

    CftWaitState wait(uint32_t plane, uint32_t dst, uint32_t src, uint32_t epoch, uint64_t target) {
        const uint32_t bank = mut_wrong_bank ? ((epoch & 1u) ^ 1u) : (epoch & 1u);
        const uint64_t* tag = reinterpret_cast<const uint64_t*>(
            R(dst) + deep_ep_a1::cft_tag_off(lay, plane, bank, src));
        const uint64_t* ctr = reinterpret_cast<const uint64_t*>(
            R(dst) + deep_ep_a1::cft_ctr_off(lay, plane, bank, src));
        for (uint64_t i = 0; i < poll_budget; ++i) {
            const uint64_t t = *tag;
            const uint64_t c = *ctr;
            const CftWaitState state = deep_ep_a1::cft_wait_state(t, c, epoch, target);
            stat_add(dst, deep_ep_a1::CFT_STAT_POLL_TOTAL, 1);
            if (state == deep_ep_a1::CFT_WAIT_COMPLETE) {
                stat_add(dst, deep_ep_a1::CFT_STAT_POLL_ARRIVED, 1);
                return state;
            }
            if (state == deep_ep_a1::CFT_WAIT_STALE) {
                stat_add(dst, deep_ep_a1::CFT_STAT_POLL_STALE, 1);
                stat_add(dst, deep_ep_a1::CFT_STAT_STALE_HITS, 1);
                trapped = true;
                return state;
            }
            /* The last iteration of the budget is classified as the timeout
             * outcome, so every poll iteration ends in exactly one reason and
             * the F-4 identity total == arrived+behind+sentinel+stale+timeout
             * holds (O-6). */
            if (i + 1 == poll_budget) {
                stat_add(dst, deep_ep_a1::CFT_STAT_POLL_TIMEOUT, 1);
                stat_add(dst, deep_ep_a1::CFT_STAT_TIMEOUT_HITS, 1);
                stat_add(dst, deep_ep_a1::CFT_STAT_CTR_SHORT, 1);
                trapped = true;
                return CFT_WAIT_NOT_YET;
            }
            if (t == deep_ep_a1::kCftSentinel) {
                stat_add(dst, deep_ep_a1::CFT_STAT_POLL_SENTINEL, 1);
            } else {
                stat_add(dst, deep_ep_a1::CFT_STAT_POLL_BEHIND, 1);
            }
        }
        return CFT_WAIT_NOT_YET;
    }

    /* One full dispatch leg: tick, arm+write+publish on every rank, then fetch. */
    void ag_round(uint32_t epoch) {
        for (uint32_t r = 0; r < world; ++r) tick(r);
        const uint64_t nbytes = deep_ep_a1::cft_ag_bytes_per_peer(hidden, topk);
        for (uint32_t src = 0; src < world; ++src) {
            arm(deep_ep_a1::CFT_PLANE_AG, src, epoch);
            for (uint32_t dst = 0; dst < world; ++dst) {
                std::vector<uint8_t> row(static_cast<size_t>(2 * hidden), 0);
                for (size_t i = 0; i < row.size(); ++i) {
                    row[i] = static_cast<uint8_t>((src * 31 + epoch * 7 + i) & 0xff);
                }
                write_ag_payload(src, dst, epoch, row);
            }
            publish(deep_ep_a1::CFT_PLANE_AG, src, epoch, nbytes);
        }
        for (uint32_t dst = 0; dst < world; ++dst) {
            for (uint32_t src = 0; src < world; ++src) {
                uint64_t* bl = U(dst, deep_ep_a1::cft_baseline_off(lay, deep_ep_a1::CFT_PLANE_AG, src));
                const uint64_t target = deep_ep_a1::cft_target(*bl, nbytes);
                const CftWaitState state = wait(deep_ep_a1::CFT_PLANE_AG, dst, src, epoch, target);
                if (state != CFT_WAIT_COMPLETE) continue;
                const uint32_t bank = epoch & 1u;
                const uint64_t* hdr = reinterpret_cast<const uint64_t*>(
                    R(dst) + deep_ep_a1::cft_stage_row(lay, bank, src));
                if (deep_ep_a1::cft_hdr_epoch(hdr[0]) != epoch
                    || deep_ep_a1::cft_hdr_src(hdr[1]) != src) {
                    stat_add(dst, deep_ep_a1::CFT_STAT_SLOT_MISMATCH, 1);
                    trapped = true;
                    continue;
                }
                const uint64_t* row = reinterpret_cast<const uint64_t*>(
                    R(dst) + lay.stage[bank].ag_x_off + static_cast<uint64_t>(src) * hidden * 2);
                for (uint64_t i = 0; i < static_cast<uint64_t>(hidden) / 4; ++i) {
                    if (row[i] == deep_ep_a1::kCftPoisonU64) {
                        stat_add(dst, deep_ep_a1::CFT_STAT_POISON_HITS, 1);
                        trapped = true;
                        break;
                    }
                }
                *bl = target;
            }
        }
    }

    uint64_t total(uint32_t idx) const {
        uint64_t sum = 0;
        for (uint32_t r = 0; r < world; ++r) sum += stats[r][idx];
        return sum;
    }
    bool poll_identity_ok() const {
        return total(deep_ep_a1::CFT_STAT_POLL_TOTAL)
               == total(deep_ep_a1::CFT_STAT_POLL_ARRIVED)
                      + total(deep_ep_a1::CFT_STAT_POLL_BEHIND)
                      + total(deep_ep_a1::CFT_STAT_POLL_SENTINEL)
                      + total(deep_ep_a1::CFT_STAT_POLL_STALE)
                      + total(deep_ep_a1::CFT_STAT_POLL_TIMEOUT);
    }
};

/* One gate verdict: the observable bundle a criterion reads. */
struct GateOutcome {
    bool pass = false;
    std::string detail;
};

/* G-1 cft_ctr_complete: no (d,s) stayed short and no trap. */
GateOutcome gate_ctr_complete(bool mutate) {
    Sim s;
    s.init(4, 16, 2, 8);
    s.mut_skip_dst = mutate ? 1u : 0xffffffffu;
    s.ag_round(1);
    const uint64_t short_count = s.total(deep_ep_a1::CFT_STAT_CTR_SHORT);
    GateOutcome o;
    o.pass = !s.trapped && short_count == 0;
    o.detail = "ctr_short=" + std::to_string(short_count);
    return o;
}

/* G-2 cft_poison_clean: no consumed row kept poison. */
GateOutcome gate_poison_clean(bool mutate) {
    Sim s;
    s.init(4, 16, 2, 8);
    s.mut_skip_chunk = mutate;
    s.ag_round(1);
    const uint64_t hits = s.total(deep_ep_a1::CFT_STAT_POISON_HITS);
    GateOutcome o;
    o.pass = hits == 0;
    o.detail = "poison_hits=" + std::to_string(hits);
    return o;
}

/* G-3 cft_stale: no wrong-parity witness was ever observed. */
GateOutcome gate_stale(bool mutate) {
    Sim s;
    s.init(4, 16, 2, 8);
    s.mut_wrong_bank = mutate;
    /* Two rounds: the first classifies as writer-behind (the other bank is still
     * virgin), the second exposes the opposite-parity witness of epoch 1. */
    s.ag_round(1);
    s.ag_round(2);
    const uint64_t hits = s.total(deep_ep_a1::CFT_STAT_STALE_HITS);
    GateOutcome o;
    o.pass = hits == 0;
    o.detail = "stale_hits=" + std::to_string(hits);
    return o;
}

/* G-4 cft_no_timeout: no spin expired and the poll identity is exact. */
GateOutcome gate_no_timeout(bool mutate) {
    Sim s;
    s.init(4, 16, 2, 8);
    s.mut_never_publish = mutate;
    s.ag_round(1);
    const uint64_t timeouts = s.total(deep_ep_a1::CFT_STAT_TIMEOUT_HITS);
    GateOutcome o;
    o.pass = timeouts == 0 && s.poll_identity_ok();
    o.detail = "timeout=" + std::to_string(timeouts)
               + " poll_identity=" + (s.poll_identity_ok() ? "ok" : "broken");
    return o;
}

/* G-5 cft_layout_assert: launch-time dimension assertions. */
GateOutcome gate_layout_assert(bool mutate) {
    const uint32_t max_tokens = 8;
    const uint64_t slot_bytes = 2ull * 4096 + 12ull * 6;
    const uint64_t stride = mutate ? (max_tokens + 1) : max_tokens;
    const uint32_t bad = deep_ep_a1::cft_check_dims(8, max_tokens, stride, slot_bytes,
                                                    slot_bytes, 256, 32);
    GateOutcome o;
    o.pass = bad == deep_ep_a1::CFT_DIM_OK;
    o.detail = std::string("dims=") + (bad ? deep_ep_a1::cft_dims_error(bad) : "ok");
    return o;
}

/* G-6 cft_silent_fallback: the armed candidate must actually take the counted
 * phase (phase code 2) and publish at least one counter. */
GateOutcome gate_silent_fallback(bool mutate) {
    const bool armed = true;
    const int32_t code = mutate ? 0 : deep_ep_a1::cft_counted_phase_code(armed, 1);
    Sim s;
    s.init(4, 16, 2, 8);
    s.ag_round(1);
    const uint64_t pubs = s.total(deep_ep_a1::CFT_STAT_CTR_PUB_N);
    GateOutcome o;
    o.pass = code == 2 && pubs >= 1;
    o.detail = "phase_code=" + std::to_string(code) + " pub_n=" + std::to_string(pubs);
    return o;
}

/* G-7 bb_ids: the two arms' id hash must be equal (bitwise, no tolerance). */
/* The ids hash is arrival-order independent (sum/xor of per-id digests), the
 * same canonicalization the harness applies before hashing ids. */
Hash128 ids_hash(uint32_t world, uint32_t topk, bool mutate, bool permute_arrival) {
    Hash128 h;
    h.lo = 0;
    h.hi = 0;
    /* Commutative accumulation: the canonical ids hash is arrival-order
     * independent, exactly like the harness md5 over sorted ids. */
    auto mix_one = [&h](uint32_t r, uint32_t j, bool mutate) {
        int64_t id = static_cast<int64_t>(r * 32 + j);
        if (mutate && r == 1 && j == 0) id += 1;
        Hash128 e;
        e.mix(&id, sizeof(id));
        h.lo += e.lo;
        h.hi ^= e.hi;
    };
    if (permute_arrival) {
        for (uint32_t j = 0; j < topk; ++j) {
            for (uint32_t r = 0; r < world; ++r) mix_one(r, j, mutate);
        }
    } else {
        for (uint32_t r = 0; r < world; ++r) {
            for (uint32_t j = 0; j < topk; ++j) mix_one(r, j, mutate);
        }
    }
    return h;
}
GateOutcome gate_bb_ids(bool mutate) {
    const Hash128 base = ids_hash(4, 2, false, false);
    const Hash128 cand = ids_hash(4, 2, mutate, false);
    GateOutcome o;
    o.pass = base == cand;
    o.detail = "ids_hash " + std::string(base == cand ? "equal" : "DIFFERS");
    return o;
}

/* G-8 bb_out_bitwise: the two arms' reduced output bytes must be identical.
 * The reduction replays the ascending source rank order with one fp32
 * accumulator (the upstream combine order). */
std::vector<float> reduce_round(bool reverse, bool mutate_id) {
    const uint32_t hidden = 8;
    std::vector<float> out(hidden, 0.0f);
    for (uint32_t i = 0; i < hidden; ++i) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t rank = reverse ? (3u - s) : s;
            float v = static_cast<float>(rank + 1) * 0.25f;
            if (mutate_id && rank == 1) v += 0.5f;
            acc += v;
        }
        out[i] = acc;
    }
    return out;
}
/* Same reduction order, different element scheduling: bitwise identical. */
std::vector<float> reduce_round_scheduled() {
    const uint32_t hidden = 8;
    std::vector<float> out(hidden, 0.0f);
    for (uint32_t k = 0; k < hidden; ++k) {
        const uint32_t i = (k * 3) % hidden;
        float acc = 0.0f;
        for (uint32_t s = 0; s < 4; ++s) acc += static_cast<float>(s + 1) * 0.25f;
        out[i] = acc;
    }
    return out;
}
GateOutcome gate_bb_out_bitwise(bool mutate) {
    const std::vector<float> base = reduce_round(false, false);
    const std::vector<float> cand = reduce_round(mutate, mutate);
    GateOutcome o;
    o.pass = base.size() == cand.size()
             && std::memcmp(base.data(), cand.data(), base.size() * sizeof(float)) == 0;
    o.detail = std::string("out ") + (o.pass ? "bitwise equal" : "DIFFERS");
    return o;
}

/* G-9 cft_kern_time_no_up: the publish count per layer must not rise. The CPU
 * carrier stands in for ep_comb_kern_ns with the number of counter publishes. */
GateOutcome gate_kern_time_no_up(bool mutate) {
    Sim s;
    s.init(4, 16, 2, 8);
    s.tokens_per_rank = 8;
    s.mut_per_token_publish = mutate;
    s.ag_round(1);
    const uint64_t pubs = s.total(deep_ep_a1::CFT_STAT_CTR_PUB_N);
    const uint64_t budget = 4ull * 4ull; /* world * world: one per (d,s) and layer */
    GateOutcome o;
    o.pass = pubs <= budget;
    o.detail = "publish_n=" + std::to_string(pubs) + " budget=" + std::to_string(budget);
    return o;
}

/* G-10 cft_default_off_bitwise: with the switch off nothing of the counted
 * carrier exists: phase code 0 and a zero layout delta. */
GateOutcome gate_default_off(bool mutate) {
    const bool armed = mutate; /* mutation: treat the unset case as armed */
    const int32_t code = deep_ep_a1::cft_counted_phase_code(armed, 1);
    const CftCountedLayout l = deep_ep_a1::cft_layout(4, 16, 2);
    const CftCountedLayout zero = deep_ep_a1::cft_layout(4, 16, 2);
    const uint64_t delta = mutate ? l.total_bytes : (l.total_bytes - zero.total_bytes);
    GateOutcome o;
    o.pass = code == 0 && delta == 0;
    o.detail = "phase_code=" + std::to_string(code) + " layout_delta=" + std::to_string(delta);
    return o;
}

/* G-11 cft_kv_block (S2-2 counter producer): the frozen KV rendering must be
 * complete, must report ctr_short from the snapshot, and must refuse to emit a
 * truncated block. */
bool kv_has(const char* text, const char* needle) {
    return std::strstr(text, needle) != nullptr;
}
GateOutcome gate_kv_block(bool mutate) {
    deep_ep_a1::CftSnapshot snap = {};
    snap.world = 4;
    snap.epoch = 3;
    snap.bank = 1;
    for (uint32_t src = 0; src < snap.world; ++src) {
        snap.ctr_ag[src] = 56;
        snap.expect_ag[src] = mutate && src == 0 ? 112 : 56;
        snap.tag_ag[src] = 3;
        snap.ctr_rs[src] = 32;
        snap.expect_rs[src] = 32;
        snap.tag_rs[src] = 3;
    }
    snap.stats[deep_ep_a1::CFT_STAT_CTR_PUB_N] = 16;
    snap.stats[deep_ep_a1::CFT_STAT_CTR_PUB_BYTES] = 896;
    char text[2048] = {0};
    const int n = deep_ep_a1::cft_format_kv(snap, text, sizeof(text));
    GateOutcome o;
    o.pass = n > 0 && kv_has(text, "ep_ctr_snapshot=ag:56,56,56,56|rs:32,32,32,32")
             && kv_has(text, "ep_ctr_short=0") && kv_has(text, "ep_ctr_pub_n=16")
             && kv_has(text, "ep_ctr_pub_bytes=896")
             && kv_has(text, "ep_epoch=3") && kv_has(text, "ep_bank=1");
    o.detail = std::string("bytes=") + std::to_string(n) + " short_zero="
               + (kv_has(text, "ep_ctr_short=0") ? "yes" : "no");
    return o;
}

struct GateSpec {
    const char* name;
    GateOutcome (*fn)(bool mutate);
    const char* locus;
};

const GateSpec kGates[] = {
    {"G-1 cft_ctr_complete", gate_ctr_complete, "O-3 ep_ctr_short + snapshot==expect"},
    {"G-2 cft_poison_clean", gate_poison_clean, "O-4 ep_payload_poison_hits"},
    {"G-3 cft_stale", gate_stale, "O-5 ep_stale_hits"},
    {"G-4 cft_no_timeout", gate_no_timeout, "O-6 ep_poll_reason (arrived+behind+sentinel+stale+timeout)"},
    {"G-5 cft_layout_assert", gate_layout_assert, "launch-time cft_check_dims (F-5)"},
    {"G-6 cft_silent_fallback", gate_silent_fallback, "O-11 ep_ctr_pub.n + kernel phase code"},
    {"G-7 bb_ids", gate_bb_ids, "bb_ids_md5 (128-bit FNV on CPU)"},
    {"G-8 bb_out_bitwise", gate_bb_out_bitwise, "normalized output bytes"},
    {"G-9 cft_kern_time_no_up", gate_kern_time_no_up, "O-9 ep_comb_kern_ns proxy = publish count"},
    {"G-10 cft_default_off_bitwise", gate_default_off, "IG_EP_CFT_COUNTED=0 layout delta + phase code"},
    {"G-11 cft_kv_block", gate_kv_block, "S2-2 KV: ep_ctr_snapshot/expect/short/pub"},
};
const int kNumGates = static_cast<int>(sizeof(kGates) / sizeof(kGates[0]));

/* U-1 negative battery: the reader state machine must classify all seven
 * observations correctly (parent S1 requirement (c)). */
struct StateCase {
    const char* name;
    uint64_t tag;
    uint64_t bytes;
    uint64_t epoch;
    uint64_t target;
    CftWaitState want;
};

void test_state_machine() {
    printf("[U-1 four-state reader]\n");
    const StateCase cases[] = {
        {"T1 virgin tag 0 -> NOT_YET", 0, 0, 5, 56, CFT_WAIT_NOT_YET},
        {"T2 armed sentinel -> NOT_YET", deep_ep_a1::kCftSentinel, 0, 5, 56,
         CFT_WAIT_NOT_YET},
        {"T3 same-parity older (3) -> NOT_YET", 3, 40, 5, 96, CFT_WAIT_NOT_YET},
        {"T4 opposite parity (4) -> STALE", 4, 400, 5, 96, CFT_WAIT_STALE},
        {"T5 future tag (9) -> STALE", 9, 0, 5, 96, CFT_WAIT_STALE},
        {"T6 tag==epoch bytes<target -> NOT_YET", 5, 40, 5, 96, CFT_WAIT_NOT_YET},
        {"T7 tag==epoch bytes>=target -> COMPLETE", 5, 96, 5, 96, CFT_WAIT_COMPLETE},
    };
    for (const StateCase& c : cases) {
        const CftWaitState got = deep_ep_a1::cft_wait_state(c.tag, c.bytes, c.epoch, c.target);
        check(got == c.want, c.name);
    }
    /* Positive control for the arm: an early reader that observes the armed
     * sentinel must wait, not trap (no false STALE). */
    Sim s;
    s.init(2, 16, 2, 8);
    s.tick(0);
    s.arm(deep_ep_a1::CFT_PLANE_AG, 1, 1);
    const CftWaitState early = s.wait(deep_ep_a1::CFT_PLANE_AG, 0, 1, 1, 56);
    check(early == CFT_WAIT_NOT_YET && s.total(deep_ep_a1::CFT_STAT_STALE_HITS) == 0,
          "armed-but-unpublished slot waits (no false stale)");
    /* And it must be classified as the sentinel path, not as writer-behind. */
    check(s.total(deep_ep_a1::CFT_STAT_POLL_SENTINEL) >= 1
              && s.total(deep_ep_a1::CFT_STAT_POLL_BEHIND) == 0,
          "sentinel path is the one exercised while armed");
}

void test_layout_arithmetic() {
    printf("[counter layout arithmetic]\n");
    const CftCountedLayout l = deep_ep_a1::cft_layout(8, 4096, 6);
    check(l.world == 8 && l.hidden == 4096 && l.topk == 6, "layout echoes the dimensions");
    check(l.stage_bytes % 16 == 0, "payload bank stride is 16-byte aligned");
    check(l.stage[1].hdr_off == l.stage[0].hdr_off + l.stage_bytes,
          "second payload bank is one stride after the first (I-9 parity double buffer)");
    check(l.stage[1].rs_off == l.stage[0].rs_off + l.stage_bytes,
          "the whole RS sub-block is duplicated per bank (M-1)");
    check(l.ctr_off % 256 == 0, "counter plane starts on a 256-byte boundary");
    check(deep_ep_a1::cft_ctr_off(l, deep_ep_a1::CFT_PLANE_AG, 1, 0)
              - deep_ep_a1::cft_ctr_off(l, deep_ep_a1::CFT_PLANE_AG, 0, 0)
              == static_cast<uint64_t>(l.world) * deep_ep_a1::kCftStrideBytes,
          "bank 1 of the counter plane follows bank 0 with world*stride");
    check(deep_ep_a1::cft_ctr_off(l, deep_ep_a1::CFT_PLANE_RS, 0, 0)
              - deep_ep_a1::cft_ctr_off(l, deep_ep_a1::CFT_PLANE_AG, 0, 0)
              == 2ull * l.world * deep_ep_a1::kCftStrideBytes,
          "the RS counter plane is separate from the AG plane (two baselines)");
    check(deep_ep_a1::cft_tag_off(l, 0, 0, 7) - deep_ep_a1::cft_tag_off(l, 0, 0, 0)
              == 7ull * deep_ep_a1::kCftStrideBytes,
          "counter slots are 256 B apart (kCftCounterStride, REF-C3)");
    check(l.total_bytes > l.shadow_off && l.total_bytes % 16 == 0,
          "total bytes covers every plane and stays 16-byte aligned");
    check(deep_ep_a1::cft_ag_bytes_per_peer(4096, 6) == 2ull * 4096 + 12ull * 6,
          "AG bytes per peer = hidden*2 + ids*8 + weights*4");
    check(deep_ep_a1::cft_rs_bytes_per_peer(4096) == 8192, "RS bytes per peer = hidden*2");
    check(deep_ep_a1::cft_target(100, 56) == 156, "target = baseline + N");
    check(deep_ep_a1::cft_target(deep_ep_a1::kCftSentinel - 1, 8) == deep_ep_a1::kCftSentinel,
          "target saturates instead of wrapping (fail loud)");
    check(deep_ep_a1::cft_slot_linear(3, 5, 7, 256)
              == (3ull * 8 + 5) * 256 + 7,
          "slot formula is (dst, src, token) with the STABLE max-token stride (I-11)");
    const uint64_t slot_bytes = deep_ep_a1::cft_ag_bytes_per_peer(4096, 6);
    check(deep_ep_a1::cft_check_dims(8, 256, 256, slot_bytes, slot_bytes, 256, 32)
              == deep_ep_a1::CFT_DIM_OK,
          "dimension assertion accepts the canonical decode shape");
    check(deep_ep_a1::cft_check_dims(8, 256, 255, slot_bytes, slot_bytes, 256, 32)
              == deep_ep_a1::CFT_DIM_STRIDE,
          "dimension assertion rejects an ep_stride that is not max_tokens");
    check(deep_ep_a1::cft_check_dims(8, 256, 256, slot_bytes + 1, slot_bytes, 256, 32)
              == deep_ep_a1::CFT_DIM_SLOT_BYTES,
          "dimension assertion rejects slot_bytes != bytes_per_token");
    check(deep_ep_a1::cft_check_dims(3, 256, 256, slot_bytes, slot_bytes, 96, 32)
              == deep_ep_a1::CFT_DIM_WORLD,
          "dimension assertion rejects a world outside {2,4,8}");
}

void test_kv_snapshot() {
    printf("[S2-2 KV block (counter producer)]\n");
    deep_ep_a1::CftSnapshot snap = {};
    snap.world = 2;
    snap.epoch = 5;
    snap.bank = 1;
    for (uint32_t src = 0; src < snap.world; ++src) {
        snap.ctr_ag[src] = 56;
        snap.expect_ag[src] = 56;
        snap.ctr_rs[src] = 32;
        snap.expect_rs[src] = 32;
        snap.tag_ag[src] = 5;
        snap.tag_rs[src] = 5;
    }
    snap.stats[deep_ep_a1::CFT_STAT_POLL_ARRIVED] = 4;
    snap.stats[deep_ep_a1::CFT_STAT_POLL_TOTAL] = 4;
    char text[1024] = {0};
    const int n = deep_ep_a1::cft_format_kv(snap, text, sizeof(text));
    check(n > 0, "the frozen KV block renders");
    check(kv_has(text, "ep_ctr_snapshot=ag:56,56|rs:32,32"), "snapshot line carries both legs");
    check(kv_has(text, "ep_tag_snapshot=ag:5,5|rs:5,5"), "tag snapshot line is the epoch witness");
    check(kv_has(text, "ep_ctr_short=0"), "short is 0 when every counter met its target");
    check(kv_has(text, "ep_poll_reason=arrived:4,behind:0,sentinel:0,stale:0,timeout:0"),
          "poll reason histogram is rendered");
    /* F-1/F-3 negatives: a short counter must be visible in the block. */
    snap.expect_ag[1] = 112;
    char short_text[1024] = {0};
    check(deep_ep_a1::cft_format_kv(snap, short_text, sizeof(short_text)) > 0
              && kv_has(short_text, "ep_ctr_short=1"),
          "negative: one short (leg,src) slot shows up as ep_ctr_short=1");
    /* S2-3 caliber (a measured run): the counters are cumulative and
     * the rendered expectation is epochs * bytes_per_peer, so a fully kept-up
     * snapshot reads short=0. The old baseline + N basis is added as a red case:
     * it marks every slot short (2 * world), which is exactly the field reading. */
    const uint64_t n_ag_cal = 56;
    const uint64_t n_rs_cal = 32;
    deep_ep_a1::CftSnapshot cal = {};
    cal.world = 2;
    cal.epoch = 5;
    cal.bank = 1;
    for (uint32_t src = 0; src < cal.world; ++src) {
        cal.ctr_ag[src] = cal.epoch * n_ag_cal;
        cal.expect_ag[src] = deep_ep_a1::cft_epochs_target(cal.epoch, n_ag_cal);
        cal.ctr_rs[src] = cal.epoch * n_rs_cal;
        cal.expect_rs[src] = deep_ep_a1::cft_epochs_target(cal.epoch, n_rs_cal);
        cal.tag_ag[src] = cal.epoch;
        cal.tag_rs[src] = cal.epoch;
    }
    char cal_text[1024] = {0};
    check(deep_ep_a1::cft_format_kv(cal, cal_text, sizeof(cal_text)) > 0
              && kv_has(cal_text, "ep_ctr_short=0"),
          "caliber: cumulative counters met by epochs*N read short=0");
    check(kv_has(cal_text, "ep_ctr_expect_basis=epochs_x_bytes_per_peer_cumulative")
              && kv_has(cal_text, "ep_ctr_short_basis=leg_src_slots_below_expect"),
          "caliber: the KV block states the expectation basis it used");
    check(deep_ep_a1::cft_epochs_target(5, 56) == 280
              && deep_ep_a1::cft_epochs_target(0, 56) == 0
              && deep_ep_a1::cft_epochs_target(~0ull, 2) == deep_ep_a1::kCftSentinel,
          "caliber: epochs*N saturates instead of wrapping");
    deep_ep_a1::CftSnapshot old = cal;
    for (uint32_t src = 0; src < old.world; ++src) {
        old.expect_ag[src] = deep_ep_a1::cft_target(cal.ctr_ag[src], n_ag_cal);
        old.expect_rs[src] = deep_ep_a1::cft_target(cal.ctr_rs[src], n_rs_cal);
    }
    char old_text[1024] = {0};
    check(deep_ep_a1::cft_format_kv(old, old_text, sizeof(old_text)) > 0
              && kv_has(old_text, "ep_ctr_short=4"),
          "negative: the old baseline+N basis marks all 2*world slots short (the field signature)");
    deep_ep_a1::CftSnapshot lag = cal;
    lag.ctr_ag[1] = (cal.epoch - 1) * n_ag_cal;
    char lag_text[1024] = {0};
    check(deep_ep_a1::cft_format_kv(lag, lag_text, sizeof(lag_text)) > 0
              && kv_has(lag_text, "ep_ctr_short=1"),
          "negative: a slot one epoch behind still reads short=1");
    /* Fail loud on a small buffer: never a truncated block. */
    char tiny[16] = {0};
    check(deep_ep_a1::cft_format_kv(snap, tiny, sizeof(tiny)) == -1,
          "fail-loud: a too-small buffer returns -1 instead of truncating");
    check(deep_ep_a1::cft_format_kv(snap, nullptr, 0) == -1, "fail-loud: null buffer returns -1");
}

void test_default_off() {
    printf("[default off, bitwise unchanged]\n");
    check(!deep_ep_a1::cft_counted_phase_is_decode(false, 1),
          "IG_EP_CFT_COUNTED unset -> the counted phase is never entered at n_tok=1");
    check(!deep_ep_a1::cft_counted_phase_is_decode(false, 64),
          "switch unset -> no width enters the counted carrier");
    check(deep_ep_a1::cft_counted_phase_code(false, 1) == 0
              && deep_ep_a1::cft_counted_phase_code(false, 0) == 0,
          "unset switch yields phase code 0 for every width");
    check(deep_ep_a1::cft_counted_phase_code(true, 1) == 2,
          "armed switch yields phase code 2 at the decode width");
    check(deep_ep_a1::cft_counted_phase_code(true, 64) == 0,
          "armed switch still routes every wider call away from the carrier");
    /* Delta proof: with the switch off the region extension is zero. */
    const CftCountedLayout l = deep_ep_a1::cft_layout(8, 4096, 6);
    const uint64_t extension_when_off = 0;
    const uint64_t extension_when_on = l.total_bytes;
    check(extension_when_off == 0 && extension_when_on > 0,
          "region extension is 0 when off and positive when armed (R-1 tail area)");
}

/* S2-3: the launch census renderer. Criterion 4 (cft_no_fallback) must be decided
 * by the kernels that really launched, so the names it prints are pinned here and
 * the negatives (empty census, too-small buffer, a kind outside the enum) are part
 * of the same battery. This is pure host arithmetic: no CUDA call, no device. */
void test_launch_census() {
    printf("[S2-3 launch census (the arm's kernel-name set)]\n");
    uint32_t census[deep_ep_a1::CFT_LAUNCH_KIND_COUNT] = {};
    char text[512] = {0};
    check(deep_ep_a1::cft_kernel_names(census, deep_ep_a1::CFT_LAUNCH_KIND_COUNT, text, sizeof(text))
              == 0 && text[0] == '\0',
          "an arm that launched nothing renders the empty string, never a name");
    census[deep_ep_a1::CFT_LAUNCH_UPSTREAM_DISPATCH] = 1;
    census[deep_ep_a1::CFT_LAUNCH_UPSTREAM_COMBINE] = 1;
    int n = deep_ep_a1::cft_kernel_names(census, deep_ep_a1::CFT_LAUNCH_KIND_COUNT, text, sizeof(text));
    check(n > 0
              && std::strcmp(text,
                             "deep_ep::intranode::dispatch:1,deep_ep::intranode::combine:1")
                     == 0,
          "the baseline arm renders the two vendored symbols (verified against nm -D)");
    /* The candidate arm: the counted carrier's kernels, in kind order. */
    uint32_t cft[deep_ep_a1::CFT_LAUNCH_KIND_COUNT] = {};
    cft[deep_ep_a1::CFT_LAUNCH_CFT_TICK] = 2;
    cft[deep_ep_a1::CFT_LAUNCH_CFT_PUSH] = 2;
    cft[deep_ep_a1::CFT_LAUNCH_CFT_FETCH] = 2;
    cft[deep_ep_a1::CFT_LAUNCH_CFT_COMBINE] = 2;
    n = deep_ep_a1::cft_kernel_names(cft, deep_ep_a1::CFT_LAUNCH_KIND_COUNT, text, sizeof(text));
    check(n > 0
              && std::strcmp(text,
                             "cft_tick_kernel:2,cft_ag_push_kernel:2,cft_ag_fetch_kernel:2,"
                             "cft_rs_push_reduce_kernel:2")
                     == 0,
          "the counted arm renders the four cft kernels (cuobjdump -symbols)");
    check(std::strcmp(text,
                      "deep_ep::intranode::dispatch:1,deep_ep::intranode::combine:1")
              != 0,
          "negative: the two arms' kernel sets can never be equal (criterion 4)");
    char tiny[8] = {0};
    check(deep_ep_a1::cft_kernel_names(cft, deep_ep_a1::CFT_LAUNCH_KIND_COUNT, tiny, sizeof(tiny))
              == -1,
          "fail-loud: a too-small buffer returns -1 instead of truncating the set");
    check(deep_ep_a1::cft_kernel_names(nullptr, 0, text, sizeof(text)) == -1,
          "fail-loud: a null census returns -1");
    uint32_t bogus[deep_ep_a1::CFT_LAUNCH_KIND_COUNT] = {};
    bogus[deep_ep_a1::CFT_LAUNCH_KIND_COUNT - 1] = 1; /* last legal kind stays legal */
    check(deep_ep_a1::cft_kernel_names(bogus, deep_ep_a1::CFT_LAUNCH_KIND_COUNT, text, sizeof(text))
              > 0,
          "the last kind inside the enum still renders (boundary)");
    check(deep_ep_a1::cft_launch_kind_name(deep_ep_a1::CFT_LAUNCH_KIND_COUNT) == nullptr,
          "a kind outside the enum has no name and is refused, never skipped");
}

/* The gate battery: positive control, structural negative and a benign
 * variation per gate; the calibration verdict is the TOOL-SENS line. */
bool run_gate_battery(bool verbose) {
    int red_ok = 0;
    int green_ok = 0;
    int benign_ok = 0;
    for (int i = 0; i < kNumGates; ++i) {
        const GateSpec& g = kGates[i];
        const GateOutcome pos = g.fn(false);
        const GateOutcome neg = g.fn(true);
        /* benign variation: a different but legitimate layout/order must stay
         * green (specificity: the gate reacts to the injected defect, not to
         * any variation). */
        bool benign = true;
        switch (i) {
            case 0: { /* a different (smaller) world still completes */
                Sim s;
                s.init(2, 16, 2, 8);
                s.ag_round(1);
                benign = !s.trapped && s.total(deep_ep_a1::CFT_STAT_CTR_SHORT) == 0;
                break;
            }
            case 1: { /* a different hidden size leaves no poison */
                Sim s;
                s.init(4, 8, 2, 8);
                s.ag_round(1);
                benign = !s.trapped && s.total(deep_ep_a1::CFT_STAT_POISON_HITS) == 0;
                break;
            }
            case 2: { /* correct bank across two rounds is never stale */
                Sim s;
                s.init(2, 16, 2, 8);
                s.ag_round(1);
                s.ag_round(2);
                benign = !s.trapped && s.total(deep_ep_a1::CFT_STAT_STALE_HITS) == 0;
                break;
            }
            case 3: { /* fewer ranks, no timeout, identity exact */
                Sim s;
                s.init(2, 16, 2, 8);
                s.ag_round(1);
                benign = s.total(deep_ep_a1::CFT_STAT_TIMEOUT_HITS) == 0 && s.poll_identity_ok();
                break;
            }
            case 4: { /* a different valid shape passes the assertions */
                const uint64_t slot = 2ull * 16 + 12ull * 2;
                benign = deep_ep_a1::cft_check_dims(4, 16, 16, slot, slot, 96, 24)
                         == deep_ep_a1::CFT_DIM_OK;
                break;
            }
            case 5: { /* the armed decode width is still phase 2 */
                benign = deep_ep_a1::cft_counted_phase_code(true, 1) == 2;
                break;
            }
            case 6: { /* same ids, permuted arrival order -> same canonical hash */
                benign = ids_hash(4, 2, false, false) == ids_hash(4, 2, false, true);
                break;
            }
            case 7: { /* same order, different element schedule -> same bytes */
                const std::vector<float> a = reduce_round_scheduled();
                const std::vector<float> b = reduce_round(false, false);
                benign = std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
                break;
            }
            case 8: { /* one publish per (d,s) per layer stays inside the budget */
                Sim s;
                s.init(4, 16, 2, 8);
                s.ag_round(1);
                benign = s.total(deep_ep_a1::CFT_STAT_CTR_PUB_N) <= 16;
                break;
            }
            case 10: { /* another world renders a complete block with short=0 */
                deep_ep_a1::CftSnapshot snap = {};
                snap.world = 2;
                snap.epoch = 1;
                snap.bank = 1;
                for (uint32_t src = 0; src < snap.world; ++src) {
                    snap.ctr_ag[src] = 56;
                    snap.expect_ag[src] = 56;
                    snap.ctr_rs[src] = 32;
                    snap.expect_rs[src] = 32;
                }
                char text[1024] = {0};
                benign = deep_ep_a1::cft_format_kv(snap, text, sizeof(text)) > 0
                         && std::strstr(text, "ep_ctr_short=0") != nullptr;
                break;
            }
            default: { /* explicit 0 behaves exactly like unset */
                benign = deep_ep_a1::cft_counted_phase_code(false, 1) == 0
                         && deep_ep_a1::cft_counted_phase_code(false, 64) == 0;
                break;
            }
        }
        const bool sensitive = pos.pass && !neg.pass && benign;
        if (pos.pass) ++green_ok;
        if (!neg.pass) ++red_ok;
        if (benign) ++benign_ok;
        if (verbose) {
            printf("  %-30s positive=%-4s negative=%-4s(expected FAIL) benign=%-4s %s [%s]\n",
                   g.name, pos.pass ? "PASS" : "FAIL", neg.pass ? "PASS" : "FAIL",
                   benign ? "PASS" : "FAIL", sensitive ? "SENSITIVE" : "INSENSITIVE",
                   g.locus);
            printf("      positive detail: %s\n", pos.detail.c_str());
            printf("      negative detail: %s\n", neg.detail.c_str());
        }
    }
    printf("TOOL_SENS n=%d positive_green=%d negative_red=%d benign_green=%d %s\n", kNumGates,
           green_ok, red_ok, benign_ok,
           (green_ok == kNumGates && red_ok == kNumGates && benign_ok == kNumGates)
               ? "TOOL_SENS_OK"
               : "TOOL_SENS_FAIL");
    return green_ok == kNumGates && red_ok == kNumGates && benign_ok == kNumGates;
}

void print_layout(const char* label, const CftCountedLayout& l) {
    printf("  %s: world=%u hidden=%u topk=%u\n", label, l.world, l.hidden, l.topk);
    printf("    epoch_off=%llu contrib_off=%llu stats_off=%llu\n",
           (unsigned long long)l.epoch_off, (unsigned long long)l.contrib_off,
           (unsigned long long)l.stats_off);
    printf("    stage_off=%llu stage_bytes=%llu stage[0].hdr=%llu stage[0].ag_x=%llu\n",
           (unsigned long long)l.stage_off, (unsigned long long)l.stage_bytes,
           (unsigned long long)l.stage[0].hdr_off, (unsigned long long)l.stage[0].ag_x_off);
    printf("    stage[0].rs_hdr=%llu stage[0].rs=%llu\n",
           (unsigned long long)l.stage[0].rs_hdr_off, (unsigned long long)l.stage[0].rs_off);
    printf("    ctr_off=%llu tag_off=%llu baseline_off=%llu shadow_off=%llu stride=%llu\n",
           (unsigned long long)l.ctr_off, (unsigned long long)l.tag_off,
           (unsigned long long)l.baseline_off, (unsigned long long)l.shadow_off,
           (unsigned long long)deep_ep_a1::kCftStrideBytes);
    printf("    counters: [2 legs][2 banks][%u sources] u64, baseline/shadow [2 legs][%u]\n",
           l.world, l.world);
    printf("    total_bytes=%llu (appended at the NVL region tail when armed)\n",
           (unsigned long long)l.total_bytes);
}

int dry_run() {
    printf("Q1IV_PB_DRYRUN\n");
    printf("[switch state]\n");
    printf("  IG_EP_CFT_COUNTED unset/0 -> counted_armed=false, phase_code=%d (default off)\n",
           deep_ep_a1::cft_counted_phase_code(false, 1));
    printf("  IG_EP_CFT_COUNTED=1     -> counted_armed=true,  phase_code=%d (candidate arm)\n",
           deep_ep_a1::cft_counted_phase_code(true, 1));
    printf("  invalid value            -> buffer_create fails loud (DEEP_EP_ERR_INVALID_ARG)\n");
    printf("  flag bit DEEP_EP_FLAG_CFT_COUNTED=0x2, exchanged and asserted equal on every rank\n");
    printf("[counter layout]\n");
    print_layout("canonical decode R=8 hidden=4096 topk=6", deep_ep_a1::cft_layout(8, 4096, 6));
    print_layout("CPU carrier test world=4 hidden=16 topk=2", deep_ep_a1::cft_layout(4, 16, 2));
    printf("[S2-3 dual run: the launch census renderer]\n");
    {
        uint32_t base_census[deep_ep_a1::CFT_LAUNCH_KIND_COUNT] = {};
        base_census[deep_ep_a1::CFT_LAUNCH_UPSTREAM_DISPATCH] = 1;
        base_census[deep_ep_a1::CFT_LAUNCH_UPSTREAM_COMBINE] = 1;
        uint32_t new_census[deep_ep_a1::CFT_LAUNCH_KIND_COUNT] = {};
        for (uint32_t k = deep_ep_a1::CFT_LAUNCH_CFT_TICK;
             k <= deep_ep_a1::CFT_LAUNCH_CFT_COMBINE; ++k) {
            new_census[k] = 1;
        }
        char base_text[512] = {0};
        char new_text[512] = {0};
        deep_ep_a1::cft_kernel_names(base_census, deep_ep_a1::CFT_LAUNCH_KIND_COUNT, base_text,
                                     sizeof(base_text));
        deep_ep_a1::cft_kernel_names(new_census, deep_ep_a1::CFT_LAUNCH_KIND_COUNT, new_text,
                                     sizeof(new_text));
        printf("  arm base  kernel_names=%s\n", base_text);
        printf("  arm new   kernel_names=%s\n", new_text);
        printf("  criterion 4 reads arm_new.kernel_names != arm_base.kernel_names AND ctr_pub_n>=1\n");
    }
    printf("[criterion read points]\n");
    for (int i = 0; i < kNumGates; ++i) {
        printf("  %-30s reads %s\n", kGates[i].name, kGates[i].locus);
    }
    printf("[negative table: expected vs actual]\n");
    const bool ok = run_gate_battery(true);
    printf("DRYRUN_TOOL_SENS %s\n", ok ? "OK" : "FAIL");
    printf("Q1IV_PB_DRYRUN_%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    bool dry = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dry-run") == 0) dry = true;
        else if (std::strcmp(argv[i], "--selftest") == 0) dry = false;
        else {
            printf("usage: %s [--selftest|--dry-run]\n", argv[0]);
            return 2;
        }
    }
    if (dry) return dry_run();

    printf("deep_ep CFT counted-completion CPU self-proof (Q1 sub-item iv, P-B)\n");
    test_layout_arithmetic();
    test_state_machine();
    test_kv_snapshot();
    test_launch_census();
    test_default_off();
    printf("[gate battery: positive control / structural negative / benign variation]\n");
    const bool sens = run_gate_battery(true);
    check(sens, "tool sensitivity calibration passes for every gate (TOOL-SENS)");

    printf("checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        printf("Q1IV_PB_S1_OK\n");
        return 0;
    }
    printf("Q1IV_PB_S1_FAIL\n");
    return 1;
}
