/* deep_ep_a2_cpu_test.cpp -- CPU-only stub test for the A2 pre-wiring.
 *
 * Covers, without any GPU work:
 *   - expert -> rank contiguous map: completeness for 2/4/8 ranks, the -1 mask
 *     passthrough and the rejection paths;
 *   - moe_align: an independent expert-major reference builds the same
 *     expert-grouped aligned CSR, and the byte-wise row gather is compared with
 *     memcmp against a naive gather (including alignment padding);
 *   - weight attribution: the corrected pipeline (align -> unweighted slots ->
 *     per-slot recv_topk_weights -> unpermute -> pure-sum combine) is compared
 *     numerically against the old run_routed_moe per-token weighted reduction,
 *     with dedicated cases for one token selecting two experts of the same rank
 *     (duplicate slots), -1 masks and zero weights;
 *   - combine: the reduction is pure addition (no weight multiplication).
 *
 * Exit code 0 and the final line "A2_CPU_OK" mean every check passed.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "deep_ep_cabi.h"
#include "deep_ep_moe_align.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char* what) {
    ++g_checks;
    if (condition) {
        printf("  ok   %s\n", what);
    } else {
        ++g_failures;
        printf("  FAIL %s\n", what);
    }
}

bool close_enough(float a, float b) {
    const float diff = std::fabs(a - b);
    return diff <= 1e-5f * (1.0f + std::fabs(a) + std::fabs(b));
}

int32_t align_up(int32_t value, int32_t alignment) {
    return ((value + alignment - 1) / alignment) * alignment;
}

/* Deterministic host reference: expert-major double loop (independent of the
 * production cursor+stable-scan implementation in deep_ep_moe_align.cpp). */
struct RefPlan {
    int32_t num_slots = 0;
    int32_t num_dst = 0;
    std::vector<int32_t> counts;
    std::vector<int32_t> offsets;
    std::vector<int32_t> src_row;
    std::vector<int32_t> src_k;
    std::vector<int32_t> dst_of_slot;
    std::vector<int32_t> src_of_slot;
};

RefPlan ref_build(const std::vector<int32_t>& idx, int32_t rows, int32_t k, int32_t experts,
                  int32_t alignment) {
    RefPlan r;
    r.counts.assign(experts, 0);
    const int64_t numel = static_cast<int64_t>(rows) * k;
    for (int64_t i = 0; i < numel; ++i) {
        if (idx[i] >= 0) ++r.counts[idx[i]];
    }
    r.offsets.assign(experts + 1, 0);
    int32_t acc = 0;
    for (int32_t e = 0; e < experts; ++e) {
        r.offsets[e] = acc;
        acc += align_up(r.counts[e], alignment);
        r.num_slots += r.counts[e];
    }
    r.offsets[experts] = acc;
    r.num_dst = acc;
    r.src_row.assign(acc, -1);
    r.src_k.assign(acc, -1);
    std::vector<int32_t> dst_by_packed(static_cast<size_t>(numel), -1);
    for (int32_t e = 0; e < experts; ++e) {
        int32_t c = 0;
        for (int64_t i = 0; i < numel; ++i) {
            if (idx[i] != e) continue;
            const int32_t d = r.offsets[e] + c;
            r.src_row[d] = static_cast<int32_t>(i / k);
            r.src_k[d] = static_cast<int32_t>(i % k);
            dst_by_packed[i] = d;
            ++c;
        }
        if (c != r.counts[e]) {
            printf("  ref_build: internal count mismatch for expert %d\n", e);
        }
    }
    r.dst_of_slot.assign(r.num_slots, -1);
    r.src_of_slot.assign(r.num_slots, -1);
    int32_t slot = 0;
    for (int64_t i = 0; i < numel; ++i) {
        if (idx[i] < 0) continue;
        r.dst_of_slot[slot] = dst_by_packed[i];
        r.src_of_slot[slot] = static_cast<int32_t>(i);
        ++slot;
    }
    return r;
}

struct PlanBuffers {
    std::vector<int32_t> offsets;
    std::vector<int32_t> counts;
    std::vector<int32_t> src_row;
    std::vector<int32_t> src_k;
    std::vector<int32_t> dst_of_slot;
    std::vector<int32_t> src_of_slot;
    deep_ep_moe_align_out out = {};
};

PlanBuffers build_plan(const std::vector<int32_t>& idx, int32_t rows, int32_t k, int32_t experts,
                       int32_t alignment, bool verbose = true) {
    PlanBuffers b;
    const int32_t cap = deep_ep_moe_align_capacity(rows, k, experts, alignment);
    b.offsets.assign(experts + 1, 0);
    b.counts.assign(experts, 0);
    b.src_row.assign(cap, 0);
    b.src_k.assign(cap, 0);
    b.dst_of_slot.assign(rows * k, 0);
    b.src_of_slot.assign(rows * k, 0);
    const deep_ep_status st =
        deep_ep_moe_align_build(idx.data(), rows, k, experts, alignment, b.offsets.data(),
                                b.counts.data(), b.src_row.data(), b.src_k.data(),
                                b.dst_of_slot.data(), b.src_of_slot.data(), &b.out);
    if (verbose) check(st == DEEP_EP_OK, "moe_align_build returns OK");
    return b;
}

bool plan_eq(const PlanBuffers& b, const RefPlan& r) {
    if (b.out.num_slots != r.num_slots || b.out.num_dst != r.num_dst) return false;
    if (b.counts != r.counts || b.offsets != r.offsets) return false;
    if (std::memcmp(b.src_row.data(), r.src_row.data(), sizeof(int32_t) * r.src_row.size()) != 0) {
        return false;
    }
    if (std::memcmp(b.src_k.data(), r.src_k.data(), sizeof(int32_t) * r.src_k.size()) != 0) {
        return false;
    }
    if (std::memcmp(b.dst_of_slot.data(), r.dst_of_slot.data(),
                    sizeof(int32_t) * r.dst_of_slot.size()) != 0) {
        return false;
    }
    if (std::memcmp(b.src_of_slot.data(), r.src_of_slot.data(),
                    sizeof(int32_t) * r.src_of_slot.size()) != 0) {
        return false;
    }
    return true;
}

bool plan_matches_ref(const PlanBuffers& b, const RefPlan& r, const char* label) {
    const bool same = plan_eq(b, r);
    ++g_checks;
    if (same) {
        printf("  ok   %s\n", label);
        return true;
    }
    ++g_failures;
    printf("  FAIL %s: plan differs from the naive expert-major reference\n", label);
    return false;
}

bool rows_match_naive(const std::vector<uint8_t>& src, const std::vector<int32_t>& idx, int32_t rows,
                      int32_t k, int32_t experts, int32_t alignment, size_t row_bytes,
                      const PlanBuffers& b, const char* label) {
    std::vector<uint8_t> got(static_cast<size_t>(b.out.num_dst) * row_bytes, 0);
    check(deep_ep_moe_align_apply_rows(src.data(), b.src_row.data(), b.out.num_dst, row_bytes,
                                       got.data()) == DEEP_EP_OK,
          "moe_align_apply_rows returns OK");
    // Naive expert-major gather with explicit alignment zero padding.
    const RefPlan r = ref_build(idx, rows, k, experts, alignment);
    std::vector<uint8_t> want(static_cast<size_t>(r.num_dst) * row_bytes, 0);
    const int64_t numel = static_cast<int64_t>(rows) * k;
    for (int32_t e = 0; e < experts; ++e) {
        int32_t c = 0;
        for (int64_t i = 0; i < numel; ++i) {
            if (idx[i] != e) continue;
            const int32_t d = r.offsets[e] + c;
            std::memcpy(want.data() + static_cast<size_t>(d) * row_bytes,
                        src.data() + static_cast<size_t>(i / k) * row_bytes, row_bytes);
            ++c;
        }
    }
    const bool same = std::memcmp(got.data(), want.data(), got.size()) == 0;
    ++g_checks;
    if (same) {
        printf("  ok   %s\n", label);
        return true;
    }
    ++g_failures;
    printf("  FAIL %s (byte-wise gather differs from the naive reference)\n", label);
    return false;
}

void test_expert_rank_map() {
    printf("[expert->rank map]\n");
    const int32_t experts = 256;
    for (int32_t ranks : {2, 4, 8}) {
        std::vector<int32_t> map(experts, -1);
        char label[96];
        snprintf(label, sizeof(label), "expert_rank_map_build experts=%d ranks=%d", experts, ranks);
        check(deep_ep_expert_rank_map_build(experts, ranks, map.data()) == DEEP_EP_OK, label);
        snprintf(label, sizeof(label), "expert_rank_map_validate experts=%d ranks=%d", experts,
                 ranks);
        check(deep_ep_expert_rank_map_validate(map.data(), experts, ranks) == DEEP_EP_OK, label);
        const int32_t per = experts / ranks;
        bool contiguous = true;
        for (int32_t e = 0; e < experts; ++e) {
            if (map[e] != e / per) contiguous = false;
        }
        snprintf(label, sizeof(label), "map is contiguous e/(experts/ranks) ranks=%d", ranks);
        check(contiguous, label);
    }
    std::vector<int32_t> map(experts, -1);
    check(deep_ep_expert_rank_map_build(experts, 8, map.data()) == DEEP_EP_OK, "build 256/8");
    check(deep_ep_expert_rank_lookup(map.data(), experts, -1) == -1, "lookup(-1) passes the mask");
    check(deep_ep_expert_rank_lookup(map.data(), experts, 0) == 0, "lookup(0) -> rank 0");
    check(deep_ep_expert_rank_lookup(map.data(), experts, 255) == 7, "lookup(255) -> rank 7");
    check(deep_ep_expert_rank_lookup(nullptr, experts, -1) == -1, "lookup(null map, -1) -> -1");
    check(deep_ep_expert_rank_lookup(nullptr, experts, 7) == 7, "lookup(null map, 7) -> 7 unsharded");
    std::vector<int32_t> bad(experts, 0);
    check(deep_ep_expert_rank_map_validate(bad.data(), experts, 8) != DEEP_EP_OK,
          "validate rejects a map where one rank owns everything");
    check(deep_ep_expert_rank_map_build(100, 8, map.data()) != DEEP_EP_OK,
          "build rejects non-divisible experts");
    check(deep_ep_expert_rank_map_build(4, 5, map.data()) != DEEP_EP_OK,
          "build rejects ranks > experts");
}

void test_moe_align() {
    printf("[moe_align CSR]\n");
    const int32_t rows = 4;
    const int32_t k = 3;
    const int32_t experts = 6;
    const int32_t alignment = 2;
    // Slots: row0: e0,e2,-1 ; row1: e2,e2,e5 ; row2: -1,-1,-1 ; row3: e5,e0,e0.
    const std::vector<int32_t> idx = {0, 2, -1, 2, 2, 5, -1, -1, -1, 5, 0, 0};
    PlanBuffers b = build_plan(idx, rows, k, experts, alignment);
    const RefPlan r = ref_build(idx, rows, k, experts, alignment);
    plan_matches_ref(b, r, "plan matches the naive expert-major reference");
    check(b.out.num_slots == 8, "8 valid slots (three -1 masked entries)");
    check(b.out.num_dst == 10, "aligned CSR length 10 (experts 0,1,2,5 padded to 2)");
    check(b.offsets[experts] == b.out.num_dst, "final expert offset == num_dst");
    // A token that selected two experts of the same rank appears once per slot.
    int e2_slots = 0;
    for (int32_t d = 0; d < b.out.num_dst; ++d) {
        if (b.src_row[d] == 1 && b.src_k[d] >= 0 && idx[1 * k + b.src_k[d]] == 2) ++e2_slots;
    }
    check(e2_slots == 2, "row 1 has two duplicate slots on the same expert");
    bool masked_absent = true;
    for (int64_t i = 0; i < static_cast<int64_t>(rows) * k; ++i) {
        if (idx[i] >= 0) continue;
        for (int32_t s = 0; s < b.out.num_slots; ++s) {
            if (b.src_of_slot[s] == i) masked_absent = false;
        }
    }
    check(masked_absent, "-1 masked entries never enter the CSR");

    const int32_t hidden = 4;
    const size_t row_bytes = static_cast<size_t>(hidden) * 2; /* bf16 rows */
    std::vector<uint8_t> src(static_cast<size_t>(rows) * row_bytes);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i * 7 + 3);
    rows_match_naive(src, idx, rows, k, experts, alignment, row_bytes, b,
                     "byte-wise row gather matches the naive reference");

    // A degenerate case: every slot masked.
    const std::vector<int32_t> none(static_cast<size_t>(rows) * k, -1);
    const PlanBuffers bn = build_plan(none, rows, k, experts, alignment);
    check(bn.out.num_slots == 0 && bn.out.num_dst == 0, "all-masked plan is empty");
    check(deep_ep_moe_align_build(idx.data(), rows, k, experts, 0, b.offsets.data(),
                                  b.counts.data(), b.src_row.data(), b.src_k.data(),
                                  b.dst_of_slot.data(), b.src_of_slot.data(), nullptr) != DEEP_EP_OK,
          "moe_align_build rejects a null out pointer");
}

void test_weight_attribution() {
    printf("[weight attribution]\n");
    const int32_t rows = 5;
    const int32_t k = 4;
    const int32_t experts = 8;
    const int32_t alignment = 1;
    const int32_t hidden = 6;
    // Include -1 entries and duplicate experts on one row.
    std::vector<int32_t> idx(static_cast<size_t>(rows) * k);
    for (int32_t t = 0; t < rows; ++t) {
        for (int32_t kk = 0; kk < k; ++kk) {
            idx[t * k + kk] = (t * k + kk) % 3 == 0 ? -1 : (t * k + kk) % experts;
        }
    }
    std::vector<float> weights(static_cast<size_t>(rows) * k);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = (i % 5 == 0) ? 0.0f : (0.25f + 0.1f * static_cast<float>(i % 7));
    }
    // Dispatch invariant: a -1 (remote / unselected) slot carries weight 0
    // (intranode.cu:307-318 zeroes it on the sending rank). The moe_align
    // pipeline drops the slot entirely, so the two forms agree only under this
    // invariant, which the dispatch path guarantees.
    for (size_t i = 0; i < weights.size(); ++i) {
        if (idx[i] < 0) weights[i] = 0.0f;
    }
    // The expert output per (token, k) pair (unweighted).
    std::vector<float> h(static_cast<size_t>(rows) * k * hidden);
    for (size_t i = 0; i < h.size(); ++i) h[i] = 0.5f * static_cast<float>(static_cast<int>(i % 11) - 5);

    const PlanBuffers b = build_plan(idx, rows, k, experts, alignment);
    const RefPlan r = ref_build(idx, rows, k, experts, alignment);
    plan_matches_ref(b, r, "attribution plan matches the reference");

    // Unweighted CSR slot outputs: slot s is packed index src_of_slot[s].
    std::vector<float> slot_in(static_cast<size_t>(b.out.num_dst) * hidden, 0.0f);
    for (int32_t s = 0; s < b.out.num_slots; ++s) {
        const int32_t packed = b.src_of_slot[s];
        const int32_t d = b.dst_of_slot[s];
        std::memcpy(slot_in.data() + static_cast<size_t>(d) * hidden,
                    h.data() + static_cast<size_t>(packed) * hidden, sizeof(float) * hidden);
    }
    std::vector<float> slot_w(static_cast<size_t>(b.out.num_dst) * hidden, 0.0f);
    check(deep_ep_moe_apply_slot_weights(slot_in.data(), weights.data(), k, b.src_row.data(),
                                         b.src_k.data(), b.out.num_dst, hidden, slot_w.data()) ==
              DEEP_EP_OK,
          "apply_slot_weights returns OK");
    bool padding_zero = true;
    for (int32_t d = 0; d < b.out.num_dst; ++d) {
        if (b.src_row[d] >= 0) continue;
        for (int32_t j = 0; j < hidden; ++j) {
            if (slot_w[static_cast<size_t>(d) * hidden + j] != 0.0f) padding_zero = false;
        }
    }
    check(padding_zero, "alignment padding writes exact zeros");

    std::vector<float> row_out(static_cast<size_t>(rows) * hidden, 0.0f);
    check(deep_ep_moe_unpermute_rows(slot_w.data(), b.src_row.data(), b.out.num_dst, hidden, rows,
                                     row_out.data()) == DEEP_EP_OK,
          "unpermute_rows returns OK");
    std::vector<int32_t> src_idx(rows);
    for (int32_t t = 0; t < rows; ++t) src_idx[t] = t;
    std::vector<float> combined(static_cast<size_t>(rows) * hidden, 0.0f);
    check(deep_ep_moe_combine_to_tokens(row_out.data(), src_idx.data(), rows, rows, hidden,
                                        combined.data()) == DEEP_EP_OK,
          "combine_to_tokens returns OK");

    // OLD run_routed_moe form (per-token weighted reduction) as the reference.
    std::vector<float> old_form(static_cast<size_t>(rows) * hidden, 0.0f);
    check(deep_ep_moe_weighted_local(h.data(), weights.data(), rows, k, hidden, old_form.data()) ==
              DEEP_EP_OK,
          "weighted_local returns OK");
    bool equivalent = true;
    for (size_t i = 0; i < old_form.size(); ++i) {
        if (!close_enough(old_form[i], combined[i])) {
            equivalent = false;
            printf("  mismatch at %zu old=%g new=%g\n", i, old_form[i], combined[i]);
        }
    }
    check(equivalent, "corrected pipeline == old per-token weighted reduction (tolerance)");

    // Explicit weight=0 case: the contribution must vanish exactly.
    std::vector<float> zero_w(static_cast<size_t>(rows) * k, 0.0f);
    std::vector<float> zeroed(static_cast<size_t>(b.out.num_dst) * hidden, 1.0f);
    deep_ep_moe_apply_slot_weights(slot_in.data(), zero_w.data(), k, b.src_row.data(),
                                   b.src_k.data(), b.out.num_dst, hidden, zeroed.data());
    bool all_zero = true;
    for (int32_t d = 0; d < b.out.num_dst; ++d) {
        for (int32_t j = 0; j < hidden; ++j) {
            if (zeroed[static_cast<size_t>(d) * hidden + j] != 0.0f) all_zero = false;
        }
    }
    check(all_zero, "weight = 0 yields exact zeros at every slot");

    // Pure-sum combine property used by the A2.1 real-machine assertion
    // combine(x) == sum(x): two rows with the same source token add up.
    const int32_t tokens = 2;
    const int32_t h2 = 3;
    const std::vector<float> rrows = {1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60};
    const std::vector<int32_t> ridx = {0, 0, 1, 1};
    std::vector<float> sums(static_cast<size_t>(tokens) * h2, 0.0f);
    check(deep_ep_moe_combine_to_tokens(rrows.data(), ridx.data(), 4, tokens, h2, sums.data()) ==
              DEEP_EP_OK,
          "combine folds two rank rows of one token");
    check(close_enough(sums[0], 5.0f) && close_enough(sums[1], 7.0f) && close_enough(sums[2], 9.0f),
          "combine row 0+1 == elementwise sum (token 0)");
    check(close_enough(sums[3], 50.0f) && close_enough(sums[4], 70.0f) && close_enough(sums[5], 90.0f),
          "combine row 2+3 == elementwise sum (token 1)");

    // A -1 source row (masked slot) is skipped, never folded into token 0.
    const std::vector<float> mrows = {7, 8, 9, 10, 11, 12};
    const std::vector<int32_t> mridx = {0, -1};
    std::vector<float> msums(3, 0.0f);
    check(deep_ep_moe_combine_to_tokens(mrows.data(), mridx.data(), 2, 1, 3, msums.data()) ==
              DEEP_EP_OK,
          "combine accepts a mixed mask");
    check(close_enough(msums[0], 7.0f) && close_enough(msums[1], 8.0f) && close_enough(msums[2], 9.0f),
          "combine skips the -1 masked source row");
}

void test_single_token_two_experts() {
    printf("[single token, two experts of the same rank]\n");
    const int32_t rows = 1;
    const int32_t k = 2;
    const int32_t experts = 8;
    const int32_t hidden = 3;
    const std::vector<int32_t> idx = {3, 7};
    const std::vector<float> weights = {0.25f, 0.5f};
    const std::vector<float> h = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const PlanBuffers b = build_plan(idx, rows, k, experts, 1);
    check(b.out.num_slots == 2 && b.out.num_dst == 2, "two slots, two CSR positions");
    check(b.src_row[0] == 0 && b.src_k[0] == 0, "slot 0 is (row 0, k 0)");
    check(b.src_row[1] == 0 && b.src_k[1] == 1, "slot 1 is (row 0, k 1)");
    std::vector<float> slot_in(2 * hidden);
    std::memcpy(slot_in.data(), h.data(), sizeof(float) * hidden);
    std::memcpy(slot_in.data() + hidden, h.data() + hidden, sizeof(float) * hidden);
    std::vector<float> slot_w(2 * hidden, 0.0f);
    deep_ep_moe_apply_slot_weights(slot_in.data(), weights.data(), k, b.src_row.data(),
                                   b.src_k.data(), 2, hidden, slot_w.data());
    std::vector<float> row(static_cast<size_t>(rows) * hidden, 0.0f);
    deep_ep_moe_unpermute_rows(slot_w.data(), b.src_row.data(), 2, hidden, rows, row.data());
    const std::vector<float> want = {0.25f * 1 + 0.5f * 4, 0.25f * 2 + 0.5f * 5,
                                     0.25f * 3 + 0.5f * 6};
    bool ok = true;
    for (int32_t j = 0; j < hidden; ++j) {
        if (!close_enough(row[j], want[j])) ok = false;
    }
    check(ok, "duplicate-slot token reduces to w0*h0 + w1*h1");
}

void test_random_sweep() {
    printf("[random sweep]\n");
    uint32_t state = 0x12345678u;
    auto rnd = [&state]() {
        state = state * 1664525u + 1013904223u;
        return state >> 8;
    };
    bool plan_ok = true;
    bool bytes_ok = true;
    bool equiv_ok = true;
    const int cases = 80;
    for (int c = 0; c < cases; ++c) {
        const int32_t rows = 1 + static_cast<int32_t>(rnd() % 12);
        const int32_t k = 1 + static_cast<int32_t>(rnd() % 6);
        const int32_t experts = 1 + static_cast<int32_t>(rnd() % 10);
        const int32_t alignment = (rnd() % 4 == 0) ? 1 : ((rnd() % 2 == 0) ? 2 : 4);
        const int32_t hidden = 1 + static_cast<int32_t>(rnd() % 8);
        const size_t row_bytes = static_cast<size_t>(1 + rnd() % 16);
        std::vector<int32_t> idx(static_cast<size_t>(rows) * k);
        for (auto& v : idx) {
            const uint32_t r = rnd();
            v = (r % 4 == 0) ? -1 : static_cast<int32_t>(r % static_cast<uint32_t>(experts));
        }
        PlanBuffers b = build_plan(idx, rows, k, experts, alignment, false);
        const RefPlan r = ref_build(idx, rows, k, experts, alignment);
        if (!plan_eq(b, r)) plan_ok = false;

        std::vector<uint8_t> src(static_cast<size_t>(rows) * row_bytes);
        for (auto& v : src) v = static_cast<uint8_t>(rnd());
        std::vector<uint8_t> got(static_cast<size_t>(b.out.num_dst) * row_bytes, 0);
        deep_ep_moe_align_apply_rows(src.data(), b.src_row.data(), b.out.num_dst, row_bytes,
                                     got.data());
        std::vector<uint8_t> want(static_cast<size_t>(r.num_dst) * row_bytes, 0);
        const int64_t numel = static_cast<int64_t>(rows) * k;
        for (int32_t e = 0; e < experts; ++e) {
            int32_t cc = 0;
            for (int64_t i = 0; i < numel; ++i) {
                if (idx[i] != e) continue;
                std::memcpy(want.data() + static_cast<size_t>(r.offsets[e] + cc) * row_bytes,
                            src.data() + static_cast<size_t>(i / k) * row_bytes, row_bytes);
                ++cc;
            }
        }
        if (std::memcmp(got.data(), want.data(), got.size()) != 0) bytes_ok = false;

        std::vector<float> weights(static_cast<size_t>(rows) * k);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = static_cast<float>(static_cast<int>(rnd() % 9) - 4) * 0.25f;
            if (idx[i] < 0) weights[i] = 0.0f;
        }
        std::vector<float> h(static_cast<size_t>(rows) * k * hidden);
        for (auto& v : h) v = static_cast<float>(static_cast<int>(rnd() % 21) - 10) * 0.5f;
        std::vector<float> slot_in(static_cast<size_t>(b.out.num_dst) * hidden, 0.0f);
        for (int32_t s = 0; s < b.out.num_slots; ++s) {
            const int32_t packed = b.src_of_slot[s];
            const int32_t d = b.dst_of_slot[s];
            std::memcpy(slot_in.data() + static_cast<size_t>(d) * hidden,
                        h.data() + static_cast<size_t>(packed) * hidden, sizeof(float) * hidden);
        }
        std::vector<float> slot_w(static_cast<size_t>(b.out.num_dst) * hidden, 0.0f);
        deep_ep_moe_apply_slot_weights(slot_in.data(), weights.data(), k, b.src_row.data(),
                                       b.src_k.data(), b.out.num_dst, hidden, slot_w.data());
        std::vector<float> row_out(static_cast<size_t>(rows) * hidden, 0.0f);
        deep_ep_moe_unpermute_rows(slot_w.data(), b.src_row.data(), b.out.num_dst, hidden, rows,
                                   row_out.data());
        std::vector<int32_t> src_idx(rows);
        for (int32_t t = 0; t < rows; ++t) src_idx[t] = t;
        std::vector<float> combined(static_cast<size_t>(rows) * hidden, 0.0f);
        deep_ep_moe_combine_to_tokens(row_out.data(), src_idx.data(), rows, rows, hidden,
                                      combined.data());
        std::vector<float> old_form(static_cast<size_t>(rows) * hidden, 0.0f);
        deep_ep_moe_weighted_local(h.data(), weights.data(), rows, k, hidden, old_form.data());
        for (size_t i = 0; i < old_form.size(); ++i) {
            if (!close_enough(old_form[i], combined[i])) equiv_ok = false;
        }
    }
    check(plan_ok, "random sweep: plan == naive reference (80 cases)");
    check(bytes_ok, "random sweep: byte gather == naive gather (80 cases)");
    check(equiv_ok, "random sweep: corrected pipeline == old form (80 cases)");
}

} // namespace

int main() {
    printf("deep_ep A2 CPU stub test\n");
    printf("version=%s\n", deep_ep_moe_align_version());
    test_expert_rank_map();
    test_moe_align();
    test_weight_attribution();
    test_single_token_two_experts();
    test_random_sweep();
    printf("checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        printf("A2_CPU_OK\n");
        return 0;
    }
    printf("A2_CPU_FAIL\n");
    return 1;
}
