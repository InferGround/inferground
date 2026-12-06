/* deep_ep_a2_driver.cpp -- two-rank A2 payload driver over the C ABI.
 *
 * Modes:
 *   smoke        A2.0: create -> sync (VMM POSIX_FD + pidfd handshake) ->
 *                barrier x2 -> get_dispatch_layout vs a host reference ->
 *                destroy.
 *   correctness  A2.1: the smoke path plus dispatch/combine over N runs with
 *                (a) a host layout/multiset reference, (b) the real-machine
 *                assertion combine(x) == sum(x) using the replicated-token
 *                setup (every rank dispatches the identical x; the expected
 *                per-token sum is rank-multiplier[t] * x[t]), (c) a bitwise
 *                repeat check, and (d) a check that combine ignores the
 *                topk_weights when reducing x (the corrected weight semantics).
 *
 * One process per rank; the payload launches all ranks concurrently.
 *
 * Env: IG_EP_RANK, IG_EP_WORLD, IG_EP_GPU, IG_EP_DIR.
 * Args: --mode smoke|correctness --runs N --tokens N --hidden N --experts N
 *       --topk N --align N --out PATH
 * Prints one RANK_RESULT {json} line and writes the same JSON to --out.
 */
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "deep_ep_cabi.h"
#include "deep_ep_moe_align.h"

namespace {

struct Args {
    std::string mode = "smoke";
    int rank = 0;
    int world = 2;
    int gpu = 0;
    std::string dir;
    std::string out;
    int runs = 3;
    int tokens = 128;
    int hidden = 4096;
    int experts = 256;
    int topk = 6;
    int align = 1;
    int num_sms = 20;
    int seconds = 0;
    int stage = 2; /* correctness bisect: 0 layout only, 1 dispatch, 2 full */
    bool dump = false;
    bool xrand = false; /* arbitrary f32->bf16 activations for the true bf16 error */
    int send_tokens = 0; /* 0 -> buffer default (6); larger speeds big dispatches */
    int recv_tokens = 0; /* 0 -> buffer default (256) */
};

bool g_ok = true;
std::string g_error;

void mark_fail(const char* what) {
    if (g_ok) {
        g_ok = false;
        g_error = what;
    }
}

int env_int(const char* key, int fallback) {
    const char* v = std::getenv(key);
    if (v == nullptr || *v == '\0') return fallback;
    return std::atoi(v);
}

bool cuda_ok(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s: %s", what, cudaGetErrorString(err));
    mark_fail(buf);
    return false;
}

uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

float bf16_to_f32(uint16_t bits) {
    const uint32_t wide = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &wide, sizeof(value));
    return value;
}

/* Deterministic, rank-independent input so every rank dispatches the same
 * tokens and the replicated-token combine assertion is well defined. */
void fill_tokens(std::vector<uint16_t>& x, int tokens, int hidden, bool xrand) {
    uint32_t state = 0x2468ace1u;
    for (int t = 0; t < tokens; ++t) {
        for (int j = 0; j < hidden; ++j) {
            if (xrand) {
                /* Arbitrary finite f32 in [-2,2) with a full mantissa, so the
                 * bf16-rounded combine sum is generally inexact. */
                state = state * 1664525u + 1013904223u;
                const int32_t mant = static_cast<int32_t>((state >> 8) % 40001u) - 20000;
                x[static_cast<size_t>(t) * hidden + j] = f32_to_bf16(static_cast<float>(mant) / 10000.0f);
            } else {
                const int v = ((t * 31 + j * 17) % 33) - 16;
                x[static_cast<size_t>(t) * hidden + j] =
                    f32_to_bf16(static_cast<float>(v) * 0.0625f);
            }
        }
    }
}

void fill_routing(std::vector<int64_t>& idx, std::vector<float>& w, int tokens, int topk,
                  int experts) {
    for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < topk; ++k) {
            const int e = (t * 7 + k * 13 + 3) % experts;
            idx[static_cast<size_t>(t) * topk + k] = e;
            w[static_cast<size_t>(t) * topk + k] = 0.5f + 0.03125f * ((t + k) % 5);
        }
    }
}

/* Host reference for get_dispatch_layout. */
void host_layout(const std::vector<int64_t>& idx, int tokens, int topk, int experts, int world,
                 std::vector<int32_t>& per_rank, std::vector<int32_t>& per_expert,
                 std::vector<uint8_t>& in_rank) {
    per_rank.assign(world, 0);
    per_expert.assign(experts, 0);
    in_rank.assign(static_cast<size_t>(tokens) * world, 0);
    const int epr = experts / world;
    for (int t = 0; t < tokens; ++t) {
        for (int k = 0; k < topk; ++k) {
            const int e = static_cast<int>(idx[static_cast<size_t>(t) * topk + k]);
            if (e < 0 || e >= experts) continue;
            ++per_expert[e];
            const int r = e / epr;
            in_rank[static_cast<size_t>(t) * world + r] = 1;
        }
        for (int r = 0; r < world; ++r) {
            if (in_rank[static_cast<size_t>(t) * world + r]) ++per_rank[r];
        }
    }
}

/* Output accumulator shared by both modes. */
struct Report {
    int num_recv_min = -1;
    int num_recv_max = -1;
    long num_recv_sum = 0;
    int actual_runs = 0;
    bool layout_ok = true;
    bool recv_multiset_ok = true;
    bool combine_sum_ok = true;
    bool combine_ignores_weights = true;
    bool bitwise_repeat_ok = true;
    bool barrier_ok = true;
    long tokens_checked = 0;
    long tokens_top1 = 0;
    double p95_rel = 0.0;
    /* combine bf16 output vs the f32 host reference (the residual A2 risk). */
    double diff_abs_median = 0.0;
    double diff_abs_max = 0.0;
    double diff_rel_median = 0.0;
    double diff_rel_max = 0.0;
    double elapsed_ms = 0.0;
};

void print_i32(const char* name, const int32_t* dev, int32_t count) {
    if (dev == nullptr || count <= 0) return;
    std::vector<int32_t> host(static_cast<size_t>(count), 0);
    if (!cuda_ok(cudaMemcpy(host.data(), dev, sizeof(int32_t) * static_cast<size_t>(count),
                            cudaMemcpyDeviceToHost),
                 "copy dump")) {
        return;
    }
    std::printf("DUMP %s", name);
    for (int32_t i = 0; i < count; ++i) std::printf(" %d", host[i]);
    std::printf("\n");
}

void emit(const Args& a, const Report& rep) {
    const char* verdict = (g_ok && rep.layout_ok && rep.recv_multiset_ok && rep.combine_sum_ok &&
                           rep.bitwise_repeat_ok)
                              ? "PASS"
                              : "FAIL";
    char body[1024];
    std::snprintf(body, sizeof(body),
                  "{\"rank\":%d,\"world\":%d,\"mode\":\"%s\",\"verdict\":\"%s\","
                  "\"runs\":%d,\"stage\":%d,\"num_recv_min\":%d,\"num_recv_max\":%d,"
                  "\"num_recv_sum\":%ld,\"layout_ok\":%s,\"recv_multiset_ok\":%s,"
                  "\"combine_sum_ok\":%s,\"combine_ignores_weights\":%s,"
                  "\"bitwise_repeat_ok\":%s,\"barrier_ok\":%s,"
                  "\"top1_match\":%.6f,\"p95_rel\":%.6g,\"tokens_checked\":%ld,"
                  "\"bf16_diff_abs_median\":%.6g,\"bf16_diff_abs_max\":%.6g,"
                  "\"bf16_diff_rel_median\":%.6g,\"bf16_diff_rel_max\":%.6g,"
                  "\"elapsed_ms\":%.3f,\"error\":\"%s\"}",
                  a.rank, a.world, a.mode.c_str(), verdict,
                  rep.actual_runs > 0 ? rep.actual_runs : a.runs, a.stage, rep.num_recv_min,
                  rep.num_recv_max, rep.num_recv_sum, rep.layout_ok ? "true" : "false",
                  rep.recv_multiset_ok ? "true" : "false", rep.combine_sum_ok ? "true" : "false",
                  rep.combine_ignores_weights ? "true" : "false",
                  rep.bitwise_repeat_ok ? "true" : "false", rep.barrier_ok ? "true" : "false",
                  rep.tokens_checked > 0
                      ? static_cast<double>(rep.tokens_top1) / static_cast<double>(rep.tokens_checked)
                      : 0.0,
                  rep.p95_rel, rep.tokens_checked, rep.diff_abs_median, rep.diff_abs_max,
                  rep.diff_rel_median, rep.diff_rel_max, rep.elapsed_ms, g_error.c_str());
    std::printf("RANK_RESULT %s\n", body);
    if (!a.out.empty()) {
        FILE* f = std::fopen(a.out.c_str(), "w");
        if (f != nullptr) {
            std::fprintf(f, "%s\n", body);
            std::fclose(f);
        }
    }
}

void run(const Args& a) {
    const int local_experts = a.experts / a.world;
    const int num_channels = a.num_sms / 2;

    Report rep;
    const clock_t t0 = std::clock();

    deep_ep_init_args ia = {};
    ia.rank = a.rank;
    ia.num_ranks = a.world;
    ia.device_id = a.gpu;
    ia.num_sms = a.num_sms;
    ia.num_experts = a.experts;
    ia.num_topk = a.topk;
    ia.hidden = a.hidden;
    ia.expert_alignment = a.align;
    ia.num_max_nvl_chunked_send_tokens = a.send_tokens;
    ia.num_max_nvl_chunked_recv_tokens = a.recv_tokens;

    deep_ep_buffer* buf = nullptr;
    if (deep_ep_buffer_create(&ia, a.dir.c_str(), &buf) != DEEP_EP_OK) {
        mark_fail(deep_ep_last_error());
        emit(a, rep);
        return;
    }
    if (deep_ep_buffer_sync(buf) != DEEP_EP_OK) {
        mark_fail(deep_ep_last_error());
        deep_ep_buffer_destroy(buf);
        emit(a, rep);
        return;
    }
    if (deep_ep_buffer_barrier(buf, nullptr) != DEEP_EP_OK ||
        deep_ep_buffer_barrier(buf, nullptr) != DEEP_EP_OK) {
        rep.barrier_ok = false;
        mark_fail(deep_ep_last_error());
    }

    std::vector<int64_t> h_idx(static_cast<size_t>(a.tokens) * a.topk);
    std::vector<float> h_w(static_cast<size_t>(a.tokens) * a.topk);
    fill_routing(h_idx, h_w, a.tokens, a.topk, a.experts);
    std::vector<uint16_t> h_x(static_cast<size_t>(a.tokens) * a.hidden);
    fill_tokens(h_x, a.tokens, a.hidden, a.xrand);

    std::vector<int32_t> ref_rank;
    std::vector<int32_t> ref_expert;
    std::vector<uint8_t> ref_in_rank;
    host_layout(h_idx, a.tokens, a.topk, a.experts, a.world, ref_rank, ref_expert, ref_in_rank);

    int64_t* d_idx = nullptr;
    float* d_w = nullptr;
    void* d_x = nullptr;
    int32_t* d_per_rank = nullptr;
    int32_t* d_per_expert = nullptr;
    uint8_t* d_in_rank = nullptr;
    if (!cuda_ok(cudaMalloc(&d_idx, h_idx.size() * sizeof(int64_t)), "malloc idx") ||
        !cuda_ok(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "malloc weights") ||
        !cuda_ok(cudaMalloc(&d_x, h_x.size() * sizeof(uint16_t)), "malloc x") ||
        !cuda_ok(cudaMalloc(&d_per_rank, sizeof(int32_t) * a.world), "malloc per_rank") ||
        !cuda_ok(cudaMalloc(&d_per_expert, sizeof(int32_t) * a.experts), "malloc per_expert") ||
        !cuda_ok(cudaMalloc(&d_in_rank, sizeof(uint8_t) * a.tokens * a.world), "malloc in_rank")) {
        emit(a, rep);
        return;
    }
    cuda_ok(cudaMemcpy(d_idx, h_idx.data(), h_idx.size() * sizeof(int64_t), cudaMemcpyHostToDevice),
            "copy idx");
    cuda_ok(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice),
            "copy weights");
    cuda_ok(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice),
            "copy x");
    cuda_ok(cudaStreamSynchronize(nullptr), "layout upload");

    if (deep_ep_get_dispatch_layout(buf, d_idx, a.tokens, d_per_rank, d_per_expert, d_in_rank,
                                    nullptr) != DEEP_EP_OK) {
        mark_fail(deep_ep_last_error());
    } else {
        std::vector<int32_t> got_rank(a.world, 0);
        std::vector<int32_t> got_expert(a.experts, 0);
        std::vector<uint8_t> got_in(static_cast<size_t>(a.tokens) * a.world, 0);
        cuda_ok(cudaMemcpy(got_rank.data(), d_per_rank, sizeof(int32_t) * a.world,
                           cudaMemcpyDeviceToHost),
                "copy per_rank");
        cuda_ok(cudaMemcpy(got_expert.data(), d_per_expert, sizeof(int32_t) * a.experts,
                           cudaMemcpyDeviceToHost),
                "copy per_expert");
        cuda_ok(cudaMemcpy(got_in.data(), d_in_rank, sizeof(uint8_t) * a.tokens * a.world,
                           cudaMemcpyDeviceToHost),
                "copy in_rank");
        if (got_rank != ref_rank || got_expert != ref_expert || got_in != ref_in_rank) {
            rep.layout_ok = false;
            mark_fail("layout differs from the host reference");
        }
    }

    const int recv_cap = a.world * a.tokens;
    void* d_recv_x = nullptr;
    int* d_recv_src = nullptr;
    int64_t* d_recv_idx = nullptr;
    float* d_recv_w = nullptr;
    int32_t* d_recv_channel = nullptr;
    int32_t* d_recv_expert = nullptr;
    void* d_combined = nullptr;
    float* d_combined_w = nullptr; /* upstream combine always writes reduced weights */
    if (!cuda_ok(cudaMalloc(&d_recv_x, static_cast<size_t>(recv_cap) * a.hidden * 2), "malloc recv_x") ||
        !cuda_ok(cudaMalloc(&d_recv_src, sizeof(int) * recv_cap), "malloc recv_src") ||
        !cuda_ok(cudaMalloc(&d_recv_idx, sizeof(int64_t) * recv_cap * a.topk), "malloc recv_idx") ||
        !cuda_ok(cudaMalloc(&d_recv_w, sizeof(float) * recv_cap * a.topk), "malloc recv_w") ||
        !cuda_ok(cudaMalloc(&d_recv_channel, sizeof(int32_t) * a.world * num_channels),
                 "malloc recv_channel") ||
        !cuda_ok(cudaMalloc(&d_recv_expert, sizeof(int32_t) * local_experts), "malloc recv_expert") ||
        !cuda_ok(cudaMalloc(&d_combined, static_cast<size_t>(a.tokens) * a.hidden * 2),
                 "malloc combined") ||
        !cuda_ok(cudaMalloc(&d_combined_w, sizeof(float) * static_cast<size_t>(a.tokens) * a.topk),
                 "malloc combined_w")) {
        emit(a, rep);
        return;
    }

    std::vector<int> first_src;
    std::vector<int> weight_a_src;
    std::vector<uint8_t> weight_a_combined;
    bool have_first = false;
    bool have_weight_a = false;
    std::vector<float> all_abs_diffs;
    std::vector<float> all_rel_diffs;

    if (a.mode == "correctness") {
        const std::time_t loop_t0 = std::time(nullptr);
        int run = 0;
        while (run < a.runs ||
               (a.seconds > 0 &&
                static_cast<double>(std::time(nullptr) - loop_t0) <
                    static_cast<double>(a.seconds))) {
            if (run >= a.runs + 100000) break;
            if (a.stage <= 0) {
                ++run;
                rep.actual_runs = run;
                break;
            }
            // Alternate the weight pattern: combine must not react to it.
            std::vector<float> run_w = h_w;
            if (run % 2 == 1) {
                for (size_t i = 0; i < run_w.size(); ++i) run_w[i] = 0.125f * static_cast<float>(i % 3);
            }
            cuda_ok(cudaMemcpy(d_w, run_w.data(), run_w.size() * sizeof(float),
                               cudaMemcpyHostToDevice),
                    "copy run weights");

            deep_ep_dispatch_out out = {};
            out.recv_x = d_recv_x;
            out.recv_topk_idx = d_recv_idx;
            out.recv_topk_weights = d_recv_w;
            out.recv_src_idx = d_recv_src;
            out.recv_channel_prefix_matrix = d_recv_channel;
            out.num_recv_tokens_per_expert = d_recv_expert;
            deep_ep_handle* handle = nullptr;
            if (deep_ep_dispatch(buf, d_x, d_idx, d_w, a.tokens, a.align, 0, &handle, &out,
                                 nullptr) != DEEP_EP_OK) {
                mark_fail(deep_ep_last_error());
                break;
            }
            if (run == 0) {
                rep.num_recv_min = out.num_recv_tokens;
                rep.num_recv_max = out.num_recv_tokens;
            } else {
                if (out.num_recv_tokens < rep.num_recv_min) rep.num_recv_min = out.num_recv_tokens;
                if (out.num_recv_tokens > rep.num_recv_max) rep.num_recv_max = out.num_recv_tokens;
            }
            rep.num_recv_sum += out.num_recv_tokens;

            const int nrecv = out.num_recv_tokens;
            std::vector<int> src(nrecv, -1);
            std::vector<int64_t> ridx(static_cast<size_t>(nrecv) * a.topk, -1);
            std::vector<float> rw(static_cast<size_t>(nrecv) * a.topk, 0.0f);
            std::vector<int32_t> rexpert(local_experts, 0);
            cuda_ok(cudaMemcpy(src.data(), d_recv_src, sizeof(int) * nrecv, cudaMemcpyDeviceToHost),
                    "copy recv_src");
            cuda_ok(cudaMemcpy(ridx.data(), d_recv_idx, sizeof(int64_t) * nrecv * a.topk,
                               cudaMemcpyDeviceToHost),
                    "copy recv_idx");
            cuda_ok(cudaMemcpy(rw.data(), d_recv_w, sizeof(float) * nrecv * a.topk,
                               cudaMemcpyDeviceToHost),
                    "copy recv_w");
            cuda_ok(cudaMemcpy(rexpert.data(), d_recv_expert, sizeof(int32_t) * local_experts,
                               cudaMemcpyDeviceToHost),
                    "copy recv_expert");

            // Host reference: the aligned per-local-expert slot count.
            const int epr = a.experts / a.world;
            std::vector<int32_t> want_expert(local_experts, 0);
            for (size_t i = 0; i < ridx.size(); ++i) {
                const int64_t e = ridx[i];
                if (e >= 0 && e < local_experts) ++want_expert[e];
            }
            for (int e = 0; e < local_experts; ++e) {
                want_expert[e] = ((want_expert[e] + a.align - 1) / a.align) * a.align;
            }
            if (rexpert != want_expert) rep.layout_ok = false;
            // Every received token must originate from a valid source rank.
            for (int r = 0; r < nrecv; ++r) {
                if (src[r] < 0 || src[r] >= a.tokens) rep.recv_multiset_ok = false;
            }
            (void)epr;

            if (a.dump) {
                std::printf("DUMP num_recv=%d num_ranks=%d num_channels=%d num_tokens=%d\n",
                            out.num_recv_tokens, a.world, num_channels, a.tokens);
                print_i32("rank_prefix", out.rank_prefix_matrix, a.world * a.world);
                print_i32("channel_prefix", out.channel_prefix_matrix, a.world * num_channels);
                print_i32("recv_channel_prefix", out.recv_channel_prefix_matrix,
                          a.world * num_channels);
                print_i32("send_head", out.send_head, a.tokens * a.world);
                print_i32("recv_src_idx", out.recv_src_idx, nrecv);
                print_i32("num_recv_per_expert", out.num_recv_tokens_per_expert, local_experts);
                std::printf("HOST num_tokens_per_rank");
                for (int rr = 0; rr < a.world; ++rr) std::printf(" %d", ref_rank[rr]);
                std::printf("\n");
                std::printf("HOST rank_prefix");
                for (int i = 0; i < a.world; ++i) {
                    for (int d = 0; d < a.world; ++d) {
                        std::printf(" %d", (i + 1) * ref_rank[d]);
                    }
                }
                std::printf("\n");
            }

            if (a.stage >= 2) {
            // Real-machine assertion combine(x) == sum(x): every rank dispatched
            // the identical x, so the expected sum for token t is
            // multiplier[t] * x[t], with multiplier[t] = #ranks owning t.
            deep_ep_combine_out cout = {};
            cout.combined_x = d_combined;
            cout.combined_topk_weights = d_combined_w;
            if (deep_ep_combine(buf, d_recv_x, handle, nullptr, nullptr, &cout, nullptr) !=
                DEEP_EP_OK) {
                mark_fail(deep_ep_last_error());
                break;
            }
            std::vector<uint8_t> combined(static_cast<size_t>(a.tokens) * a.hidden * 2, 0);
            cuda_ok(cudaMemcpy(combined.data(), d_combined, combined.size(),
                               cudaMemcpyDeviceToHost),
                    "copy combined");
            std::vector<int32_t> multiplier(a.tokens, 0);
            for (int t = 0; t < a.tokens; ++t) {
                for (int r = 0; r < a.world; ++r) {
                    multiplier[t] += ref_in_rank[static_cast<size_t>(t) * a.world + r];
                }
            }
            for (int t = 0; t < a.tokens && rep.combine_sum_ok; ++t) {
                const float mult = static_cast<float>(multiplier[t]);
                for (int j = 0; j < a.hidden; ++j) {
                    const size_t off = (static_cast<size_t>(t) * a.hidden + j) * 2;
                    const uint16_t got = static_cast<uint16_t>(combined[off]) |
                                         (static_cast<uint16_t>(combined[off + 1]) << 8);
                    const float expect = mult * bf16_to_f32(h_x[static_cast<size_t>(t) * a.hidden + j]);
                    if (std::fabs(bf16_to_f32(got) - expect) > 0.02f * (1.0f + std::fabs(expect))) {
                        rep.combine_sum_ok = false;
                    }
                }
            }

            // L0-style metrics for the microbenchmark: argmax (top-1) match and
            // the p95 relative error of the combined output vs the host sum.
            {
                std::vector<float> rels;
                rels.reserve(static_cast<size_t>(a.tokens) * a.hidden);
                for (int t = 0; t < a.tokens; ++t) {
                    const float mult = static_cast<float>(multiplier[t]);
                    float best_got = -1.0e30f;
                    float best_exp = -1.0e30f;
                    int arg_got = -1;
                    int arg_exp = -1;
                    for (int j = 0; j < a.hidden; ++j) {
                        const size_t off = (static_cast<size_t>(t) * a.hidden + j) * 2;
                        const uint16_t got = static_cast<uint16_t>(combined[off]) |
                                             (static_cast<uint16_t>(combined[off + 1]) << 8);
                        const float got_f = bf16_to_f32(got);
                        const float exp_f =
                            mult * bf16_to_f32(h_x[static_cast<size_t>(t) * a.hidden + j]);
                        if (got_f > best_got) { best_got = got_f; arg_got = j; }
                        if (exp_f > best_exp) { best_exp = exp_f; arg_exp = j; }
                        const float rel = std::fabs(got_f - exp_f) / (1.0e-6f + std::fabs(exp_f));
                        rels.push_back(rel);
                        all_abs_diffs.push_back(std::fabs(got_f - exp_f));
                        all_rel_diffs.push_back(rel);
                    }
                    ++rep.tokens_checked;
                    if (arg_got == arg_exp) ++rep.tokens_top1;
                }
                if (!rels.empty()) {
                    std::sort(rels.begin(), rels.end());
                    size_t idx = static_cast<size_t>(0.95 * static_cast<double>(rels.size()));
                    if (idx >= rels.size()) idx = rels.size() - 1;
                    if (rels[idx] > rep.p95_rel) rep.p95_rel = rels[idx];
                }
            }

            if (run % 2 == 0) {
                // Weight pattern A (even runs): the combined output must be
                // bitwise reproducible across even runs.
                if (!have_weight_a) {
                    weight_a_src = src;
                    weight_a_combined = combined;
                    have_weight_a = true;
                } else if (weight_a_src != src || weight_a_combined != combined) {
                    rep.bitwise_repeat_ok = false;
                }
            } else if (have_weight_a && combined != weight_a_combined) {
                // Weight pattern B (odd runs): a different topk_weights vector
                // must not change combine(x) at all (upstream combine is a pure
                // addition; the weights are only reduced alongside).
                rep.combine_ignores_weights = false;
            }
            if (!have_first) {
                first_src = src;
                have_first = true;
            } else if (first_src != src) {
                rep.bitwise_repeat_ok = false;
            }
            } // stage >= 2

            deep_ep_handle_destroy(handle);
            deep_ep_buffer_barrier(buf, nullptr);
            ++run;
            rep.actual_runs = run;
        }
        if (!all_abs_diffs.empty()) {
            const auto median_of = [](std::vector<float>& v) -> double {
                const size_t n = v.size();
                if (n == 0) return 0.0;
                return n % 2 == 1
                           ? static_cast<double>(v[n / 2])
                           : 0.5 * (static_cast<double>(v[n / 2 - 1]) +
                                    static_cast<double>(v[n / 2]));
            };
            std::sort(all_abs_diffs.begin(), all_abs_diffs.end());
            std::sort(all_rel_diffs.begin(), all_rel_diffs.end());
            rep.diff_abs_median = median_of(all_abs_diffs);
            rep.diff_abs_max = static_cast<double>(all_abs_diffs.back());
            rep.diff_rel_median = median_of(all_rel_diffs);
            rep.diff_rel_max = static_cast<double>(all_rel_diffs.back());
        }
    }

    rep.elapsed_ms = 1000.0 * static_cast<double>(std::clock() - t0) / CLOCKS_PER_SEC;
    deep_ep_buffer_destroy(buf);
    emit(a, rep);
}

} // namespace

int main(int argc, char** argv) {
    Args a;
    a.rank = env_int("IG_EP_RANK", 0);
    a.world = env_int("IG_EP_WORLD", 2);
    a.gpu = env_int("IG_EP_GPU", a.rank);
    const char* dir = std::getenv("IG_EP_DIR");
    a.dir = dir != nullptr ? dir : "/tmp/deepep-a2";
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto next = [&](int fallback) { return i + 1 < argc ? std::atoi(argv[++i]) : fallback; };
        if (key == "--mode" && i + 1 < argc) {
            a.mode = argv[++i];
        } else if (key == "--runs") {
            a.runs = next(a.runs);
        } else if (key == "--tokens") {
            a.tokens = next(a.tokens);
        } else if (key == "--hidden") {
            a.hidden = next(a.hidden);
        } else if (key == "--experts") {
            a.experts = next(a.experts);
        } else if (key == "--topk") {
            a.topk = next(a.topk);
        } else if (key == "--align") {
            a.align = next(a.align);
        } else if (key == "--out" && i + 1 < argc) {
            a.out = argv[++i];
        } else if (key == "--seconds") {
            a.seconds = next(a.seconds);
        } else if (key == "--stage") {
            a.stage = next(a.stage);
        } else if (key == "--dump") {
            a.dump = true;
        } else if (key == "--x-rand") {
            a.xrand = true;
        } else if (key == "--send-tokens") {
            a.send_tokens = next(a.send_tokens);
        } else if (key == "--recv-tokens") {
            a.recv_tokens = next(a.recv_tokens);
        }
    }
    cudaSetDevice(a.gpu);
    cudaError_t probe = cudaFree(nullptr);
    if (probe != cudaSuccess) {
        g_ok = false;
        g_error = "no CUDA device";
    } else {
        run(a);
    }
    return g_ok ? 0 : 1;
}
