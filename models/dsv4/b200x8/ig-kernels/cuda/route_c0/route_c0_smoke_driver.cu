/* route_c0_smoke_driver.cu -- one-process-per-rank standalone driver for the
 * C1 smoke of the line-1 adoption lane (section B-16.1: NCCL all-gather /
 * reduce-scatter-sum + local routing adaptation).
 *
 * The driver is HOST-ONLY CUDA (no __global__ kernels): it allocates device
 * buffers, drives the C ABI in models/dsv4/b200x8/ig-kernels/cuda/route_c0/
 * deep_ep_nccl_ag_rs.h, and verifies the wire result against a host reference
 * built from the same seed. The payload script (scripts/dsv4/
 * route-c0-smoke-payload.sh) launches one process per rank, concurrently.
 *
 * Arms:
 *   uniform   sizes[r] = tokens for every rank  -> ncclAllGather path
 *   variable  sizes[r] = tokens - (r % 2)        -> grouped ncclBroadcast path
 * Each arm runs --reps times (eager), then the G-C3 arm attempts a CUDA graph
 * capture of the same AG+RS pair and, on success, replays it and compares.
 *
 * Checks (hard, per rank):
 *   ag_hidden_exact   gathered hidden rows byte-equal the host reference
 *   ag_ids_exact      gathered topk ids  equal the host reference (same seed)
 *   ag_weights_exact  gathered fp32 weights equal the host reference
 *   no_nan            no NaN/Inf in the gathered/reduced buffers
 *   rs_sum_exact      reduce-scatter result byte-equal the host reference
 *   route_invariant   sum over ranks of selected rows == total_tokens * topk
 *   G-C3              captures>=1 and illegal==0 on success, otherwise a named
 *                     refusal reason plus the eager fallback (never silent)
 *
 * Timing segments (per rep, written to the rank report):
 *   seg_coll_ag_ns  device event elapsed around the all-gather calls
 *   ep_wait_ns      host wait for the all-gather to drain after launch
 *   seg_coll_rs_ns  device event elapsed around the reduce-scatter call
 *   route_ns        host time of deep_ep_agrs_route_local
 *   graph_ns        device event elapsed around one graph replay (G-C3 arm)
 *
 * Modes:
 *   --dry-run   print the plan and ROUTE_C0_DRY_RUN_OK; touches no CUDA
 *   (default)   if IG_EP_NCCL_AG_RS != 1, print the default-off precondition
 *               loudly and ROUTE_C0_DEFAULT_OFF_OK; touches no CUDA
 *   otherwise   the real 8-rank arm
 *
 * English-only code.
 */
#include "deep_ep_nccl_ag_rs.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Args {
    int rank = 0;
    int world = 8;
    int tokens = 8;
    int hidden = 7168;
    int experts = 256;
    int topk = 8;
    int reps = 5;
    int seed = 20261011;
    bool dry = false;
    bool no_graph = false;
    std::string out = ".";
    std::string rdzv = ".";
};

void usage() {
    std::printf(
        "usage: route_c0_smoke_driver --rank R --world W --out DIR --rdzv DIR\n"
        "       [--tokens T] [--hidden H] [--experts E] [--topk K] [--reps N]\n"
        "       [--seed S] [--no-graph] [--dry-run]\n");
}

bool parse_i(const char* s, int* out) {
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0') return false;
    *out = (int)v;
    return true;
}

bool parse_args(int argc, char** argv, Args* a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&](const char** v) {
            if (i + 1 >= argc) return false;
            *v = argv[++i];
            return true;
        };
        const char* v = nullptr;
        if (k == "--rank" && next(&v)) { if (!parse_i(v, &a->rank)) return false; }
        else if (k == "--world" && next(&v)) { if (!parse_i(v, &a->world)) return false; }
        else if (k == "--tokens" && next(&v)) { if (!parse_i(v, &a->tokens)) return false; }
        else if (k == "--hidden" && next(&v)) { if (!parse_i(v, &a->hidden)) return false; }
        else if (k == "--experts" && next(&v)) { if (!parse_i(v, &a->experts)) return false; }
        else if (k == "--topk" && next(&v)) { if (!parse_i(v, &a->topk)) return false; }
        else if (k == "--reps" && next(&v)) { if (!parse_i(v, &a->reps)) return false; }
        else if (k == "--seed" && next(&v)) { if (!parse_i(v, &a->seed)) return false; }
        else if (k == "--out" && next(&v)) { a->out = v; }
        else if (k == "--rdzv" && next(&v)) { a->rdzv = v; }
        else if (k == "--no-graph") { a->no_graph = true; }
        else if (k == "--dry-run") { a->dry = true; }
        else if (k == "-h" || k == "--help") { usage(); std::exit(0); }
        else { std::fprintf(stderr, "route-c0: unknown argument %s\n", k.c_str()); return false; }
    }
    return true;
}

/* Fail loud and exit non-zero: the payload treats any rank failure as FAIL. */
void die(const std::string& msg) {
    std::fprintf(stderr, "route-c0: FATAL %s\n", msg.c_str());
    std::exit(1);
}

void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        die(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

/* Round-to-nearest-even float32 -> bf16 bits (host side; mirrors the repo's
 * cuda_bf16 stub helper). Inputs are small integers in this driver, so every
 * value and every partial sum is exact in bf16. */
uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
    u += bias;
    return (uint16_t)(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Lcg {
    uint32_t s;
    explicit Lcg(uint32_t seed) : s(seed) {}
    uint32_t next() { s = s * 1664525u + 1013904223u; return s; }
    int below(int n) { return (int)(next() % (uint32_t)n); }
};

/* Host reference for the dispatch gather: rank r owns global rows
 * [r*tokens, r*tokens + sizes[r]) of a globally deterministic pattern. */
inline int g_row(const Args& a, int rank, int t) { return rank * a.tokens + t; }

std::vector<uint16_t> ref_hidden(const Args& a, const std::vector<int>& sizes) {
    int total = 0;
    for (int r = 0; r < a.world; ++r) total += sizes[(size_t)r];
    std::vector<uint16_t> out((size_t)total * a.hidden, 0);
    int row = 0;
    for (int r = 0; r < a.world; ++r) {
        for (int t = 0; t < sizes[(size_t)r]; ++t, ++row) {
            const int g = g_row(a, r, t);
            for (int h = 0; h < a.hidden; ++h) {
                const int v = (g * 7 + h * 13) % 64;  /* 0..63, exact in bf16 */
                out[(size_t)row * a.hidden + h] = f32_to_bf16((float)v);
            }
        }
    }
    return out;
}

std::vector<int32_t> ref_ids(const Args& a, const std::vector<int>& sizes) {
    std::vector<int32_t> global((size_t)a.world * a.tokens * a.topk, 0);
    Lcg rng((uint32_t)a.seed);
    for (size_t i = 0; i < global.size(); ++i) global[i] = rng.below(a.experts);
    int total = 0;
    for (int r = 0; r < a.world; ++r) total += sizes[(size_t)r];
    std::vector<int32_t> out((size_t)total * a.topk, 0);
    int row = 0;
    for (int r = 0; r < a.world; ++r) {
        for (int t = 0; t < sizes[(size_t)r]; ++t, ++row) {
            const int g = g_row(a, r, t);
            for (int k = 0; k < a.topk; ++k) {
                out[(size_t)row * a.topk + k] = global[(size_t)g * a.topk + k];
            }
        }
    }
    return out;
}

std::vector<float> ref_weights(const Args& a, const std::vector<int>& sizes) {
    int total = 0;
    for (int r = 0; r < a.world; ++r) total += sizes[(size_t)r];
    std::vector<float> out((size_t)total * a.topk, 0.0f);
    int row = 0;
    for (int r = 0; r < a.world; ++r) {
        for (int t = 0; t < sizes[(size_t)r]; ++t, ++row) {
            const int g = g_row(a, r, t);
            for (int k = 0; k < a.topk; ++k) {
                out[(size_t)row * a.topk + k] = (float)(((g + k) % 4) + 1) * 0.25f;
            }
        }
    }
    return out;
}

/* Reduce-scatter reference. NCCL semantics: rank i receives the i-th chunk of
 * the reduced result, so this rank's expected output is the reduction of every
 * rank's chunk r (r = this rank) and nothing else. The earlier version wrote
 * every chunk into one buffer and left chunk world-1 in it (measured on a B200 host
 * 2026-10-12: u_rs_sum_exact=0 on 7 of 8 ranks). Chunk values: sum over ranks
 * of (r+1)*((e%4)+1) + (c%8) -> 36*((e%4)+1) + world*(c%8); max 200, exact.
 * The buffer is exactly this rank's chunk (sizes[rank] rows), never the full
 * max-token buffer: a variable-size arm leaves the tail rows stale, and
 * comparing them flagged every odd rank (measured on a B200 host 2026-10-12,
 * v_rs_sum_exact=0 on ranks 1/3/5/7). */
std::vector<uint16_t> ref_rs(const Args& a, const std::vector<int>& sizes) {
    const int c = a.rank;
    std::vector<uint16_t> out((size_t)sizes[(size_t)c] * a.hidden, 0);
    for (int j = 0; j < sizes[(size_t)c]; ++j) {
        for (int e = 0; e < a.hidden; ++e) {
            const int v = 36 * ((e % 4) + 1) + a.world * (c % 8);
            out[(size_t)j * a.hidden + e] = f32_to_bf16((float)v);
        }
    }
    return out;
}

struct ArmResult {
    bool ag_hidden_exact = false;
    bool ag_ids_exact = false;
    bool ag_weights_exact = false;
    bool no_nan = false;
    bool rs_sum_exact = false;
    bool route_invariant = false;
    int64_t selected = 0;
    double med_ag_ns = 0.0;
    double med_wait_ns = 0.0;
    double med_rs_ns = 0.0;
    double med_route_ns = 0.0;
    int reps = 0;
};

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void wait_file(const std::string& path, int timeout_s) {
    for (int i = 0; i < timeout_s * 100; ++i) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (f != nullptr) { std::fclose(f); return; }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    die("rendezvous timeout waiting for " + path);
}

void write_file_atomic(const std::string& path, const void* data, size_t n) {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) die("cannot write " + tmp);
    if (std::fwrite(data, 1, n, f) != n) { std::fclose(f); die("short write " + tmp); }
    std::fclose(f);
    if (std::rename(tmp.c_str(), path.c_str()) != 0) die("rename to " + path);
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    if (!parse_args(argc, argv, &a)) { usage(); return 2; }
    if (a.world != 2 && a.world != 4 && a.world != 8) {
        std::fprintf(stderr, "route-c0: world=%d not in {2,4,8}\n", a.world);
        return 2;
    }

    if (a.dry) {
        std::printf("[route-c0] DRY RUN rank=%d world=%d tokens=%d hidden=%d experts=%d topk=%d reps=%d\n",
                    a.rank, a.world, a.tokens, a.hidden, a.experts, a.topk, a.reps);
        std::printf("[route-c0] out=%s rdzv=%s\n", a.out.c_str(), a.rdzv.c_str());
        std::printf("[route-c0] arms: uniform + variable; graph arm: %s\n",
                    a.no_graph ? "disabled" : "attempt");
        std::printf("ROUTE_C0_DRY_RUN_OK rank=%d\n", a.rank);
        return 0;
    }

    if (!deep_ep_agrs_enabled()) {
        std::printf("[route-c0] PRECONDITION IG_EP_NCCL_AG_RS is not 1 -> default OFF, no NCCL call\n");
        std::printf("[route-c0] rank=%d world=%d out=%s\n", a.rank, a.world, a.out.c_str());
        std::printf("ROUTE_C0_DEFAULT_OFF_OK rank=%d\n", a.rank);
        return 0;
    }

    /* ---- precondition block (loud, before any CUDA call) ---- */
    const char* algo = std::getenv("NCCL_ALGO");
    const char* proto = std::getenv("NCCL_PROTO");
    std::printf("[route-c0] PRECONDITION enabled=1 rank=%d world=%d tokens=%d hidden=%d experts=%d topk=%d reps=%d\n",
                a.rank, a.world, a.tokens, a.hidden, a.experts, a.topk, a.reps);
    std::printf("[route-c0] PRECONDITION abi=%s\n", deep_ep_agrs_abi_version());
    std::printf("[route-c0] PRECONDITION NCCL_ALGO=%s NCCL_PROTO=%s\n", algo ? algo : "(unset)",
                proto ? proto : "(unset)");
    std::fflush(stdout);

    const int world = a.world;
    const int rank = a.rank;
    std::vector<int> sizes_u((size_t)world, a.tokens);
    std::vector<int> sizes_v((size_t)world, a.tokens);
    for (int r = 0; r < world; ++r) sizes_v[(size_t)r] = a.tokens - (r % 2);

    /* Pure validation first: red here means the plan itself is wrong. */
    for (const auto& arm : {std::string("uniform"), std::string("variable")}) {
        const std::vector<int>& sz = (arm == "uniform") ? sizes_u : sizes_v;
        deep_ep_agrs_ag_stats ag;
        deep_ep_agrs_rs_stats rs;
        deep_ep_agrs_status st = deep_ep_agrs_validate_ag(world, sz.data(), a.hidden,
                                                          DEEP_EP_AGRS_DTYPE_BF16,
                                                          (int64_t)world * a.tokens, rank, &ag);
        if (st != DEEP_EP_AGRS_OK) die(std::string("validate_ag ") + arm + ": " + deep_ep_agrs_last_error());
        st = deep_ep_agrs_validate_rs(world, a.tokens, a.hidden, DEEP_EP_AGRS_DTYPE_BF16,
                                      (int64_t)world * a.tokens, &rs);
        if (st != DEEP_EP_AGRS_OK) die(std::string("validate_rs ") + arm + ": " + deep_ep_agrs_last_error());
        std::printf("[route-c0] plan %s: total_tokens=%lld ag_bytes_per_rank=%lld rs_bytes_in=%lld rs_bytes_out=%lld\n",
                    arm.c_str(), (long long)ag.total_tokens, (long long)ag.ag_bytes_per_rank,
                    (long long)rs.rs_bytes_in, (long long)rs.rs_bytes_out);
    }

    cuda_ok(cudaSetDevice(0), "cudaSetDevice");

    /* ---- communicator via the lane's own rendezvous ---- */
    char id[DEEP_EP_AGRS_UNIQUE_ID_BYTES];
    std::memset(id, 0, sizeof(id));
    const std::string id_path = a.rdzv + "/unique_id.bin";
    const std::string ready_path = a.rdzv + "/ready." + std::to_string(rank) + ".txt";
    if (rank == 0) {
        deep_ep_agrs_status st = deep_ep_agrs_comm_get_unique_id(id);
        if (st != DEEP_EP_AGRS_OK) die(std::string("comm_get_unique_id: ") + deep_ep_agrs_last_error());
        write_file_atomic(id_path, id, sizeof(id));
    } else {
        wait_file(id_path, 180);
    }
    if (rank != 0) {
        FILE* f = std::fopen(id_path.c_str(), "rb");
        if (f == nullptr) die("cannot read " + id_path);
        if (std::fread(id, 1, sizeof(id), f) != sizeof(id)) { std::fclose(f); die("short read unique id"); }
        std::fclose(f);
    }
    /* Start barrier: everyone has the id and is about to create the comm. */
    {
        const char one = '1';
        write_file_atomic(ready_path, &one, 1);
        for (int r = 0; r < world; ++r) {
            wait_file(a.rdzv + "/ready." + std::to_string(r) + ".txt", 180);
        }
    }
    deep_ep_agrs_comm comm = nullptr;
    {
        deep_ep_agrs_status st = deep_ep_agrs_comm_create(id, world, rank, &comm);
        if (st != DEEP_EP_AGRS_OK) die(std::string("comm_create: ") + deep_ep_agrs_last_error());
    }
    int32_t nccl_version = 0;
    if (deep_ep_agrs_nccl_version(&nccl_version) == DEEP_EP_AGRS_OK) {
        std::printf("[route-c0] NCCL runtime version=%d (23102 = 2.31.2)\n", nccl_version);
    }

    /* ---- device buffers (sized for the worst arm) ---- */
    const size_t total_max = (size_t)world * a.tokens;
    uint16_t* d_hidden_send = nullptr;
    uint16_t* d_hidden_recv = nullptr;
    int32_t* d_ids_send = nullptr;
    int32_t* d_ids_recv = nullptr;
    float* d_w_send = nullptr;
    float* d_w_recv = nullptr;
    uint16_t* d_rs_send = nullptr;
    uint16_t* d_rs_recv = nullptr;
    int32_t* d_cnt_send = nullptr;
    int32_t* d_cnt_recv = nullptr;
    cuda_ok(cudaMalloc((void**)&d_hidden_send, (size_t)a.tokens * a.hidden * 2), "cudaMalloc hidden_send");
    cuda_ok(cudaMalloc((void**)&d_hidden_recv, total_max * a.hidden * 2), "cudaMalloc hidden_recv");
    cuda_ok(cudaMalloc((void**)&d_ids_send, (size_t)a.tokens * a.topk * 4), "cudaMalloc ids_send");
    cuda_ok(cudaMalloc((void**)&d_ids_recv, total_max * a.topk * 4), "cudaMalloc ids_recv");
    cuda_ok(cudaMalloc((void**)&d_w_send, (size_t)a.tokens * a.topk * 4), "cudaMalloc w_send");
    cuda_ok(cudaMalloc((void**)&d_w_recv, total_max * a.topk * 4), "cudaMalloc w_recv");
    cuda_ok(cudaMalloc((void**)&d_rs_send, total_max * a.hidden * 2), "cudaMalloc rs_send");
    cuda_ok(cudaMalloc((void**)&d_rs_recv, (size_t)a.tokens * a.hidden * 2), "cudaMalloc rs_recv");
    cuda_ok(cudaMalloc((void**)&d_cnt_send, (size_t)world * 4), "cudaMalloc cnt_send");
    cuda_ok(cudaMalloc((void**)&d_cnt_recv, (size_t)world * world * 4), "cudaMalloc cnt_recv");

    cudaStream_t stream = nullptr;
    cudaStream_t cap_stream = nullptr;
    cuda_ok(cudaStreamCreate(&stream), "cudaStreamCreate");
    cuda_ok(cudaStreamCreate(&cap_stream), "cudaStreamCreate cap");
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr;
    cuda_ok(cudaEventCreate(&ev0), "cudaEventCreate ev0");
    cuda_ok(cudaEventCreate(&ev1), "cudaEventCreate ev1");
    cuda_ok(cudaEventCreate(&ev2), "cudaEventCreate ev2");
    cuda_ok(cudaEventCreate(&ev3), "cudaEventCreate ev3");

    /* ---- per-arm host data ---- */
    std::vector<uint16_t> h_hidden((size_t)a.tokens * a.hidden, 0);
    std::vector<int32_t> h_ids((size_t)a.tokens * a.topk, 0);
    std::vector<float> h_w((size_t)a.tokens * a.topk, 0.0f);
    /* The reduce-scatter send buffer is refilled per arm: the chunk offsets
     * depend on sizes[], so a single global fill would be wrong for the
     * variable arm (and silently so). */
    {
        Lcg rng((uint32_t)a.seed);
        std::vector<int32_t> global((size_t)world * a.tokens * a.topk, 0);
        for (size_t i = 0; i < global.size(); ++i) global[i] = rng.below(a.experts);
        for (int t = 0; t < a.tokens; ++t) {
            const int g = g_row(a, rank, t);
            for (int h = 0; h < a.hidden; ++h) {
                h_hidden[(size_t)t * a.hidden + h] = f32_to_bf16((float)((g * 7 + h * 13) % 64));
            }
            for (int k = 0; k < a.topk; ++k) {
                h_ids[(size_t)t * a.topk + k] = global[(size_t)g * a.topk + k];
                h_w[(size_t)t * a.topk + k] = (float)(((g + k) % 4) + 1) * 0.25f;
            }
        }
    }

    cuda_ok(cudaMemcpy(d_hidden_send, h_hidden.data(), h_hidden.size() * 2, cudaMemcpyHostToDevice), "memcpy hidden");
    cuda_ok(cudaMemcpy(d_ids_send, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice), "memcpy ids");
    cuda_ok(cudaMemcpy(d_w_send, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice), "memcpy weights");
    cuda_ok(cudaMemset(d_cnt_send, 0, (size_t)world * 4), "memset cnt_send");

    /* Per-arm reduce-scatter payload: chunk c rows carry
     * (rank+1)*((e%4)+1) + (c%8); the sum over ranks is then
     * 36*((e%4)+1) + world*(c%8), exact in bf16 (max 200). The layout depends on
     * sizes[], so every arm (and the graph arm) must refill it; leaving the
     * variable-arm layout in place made the uniform graph replay mismatch on
     * ranks 1..7 (measured on a B200 host 2026-10-12). */
    auto fill_rs_send = [&](const std::vector<int>& sizes) {
        std::vector<uint16_t> h_rs((size_t)total_max * a.hidden, 0);
        size_t row = 0;
        for (int c = 0; c < world; ++c) {
            for (int j = 0; j < sizes[(size_t)c]; ++j, ++row) {
                for (int e = 0; e < a.hidden; ++e) {
                    h_rs[row * (size_t)a.hidden + (size_t)e] =
                        f32_to_bf16((float)((rank + 1) * ((e % 4) + 1) + (c % 8)));
                }
            }
        }
        cuda_ok(cudaMemcpy(d_rs_send, h_rs.data(), h_rs.size() * 2, cudaMemcpyHostToDevice),
                "memcpy rs_send");
    };

    auto run_arm = [&](const std::string& arm, const std::vector<int>& sizes) -> ArmResult {
        ArmResult res;
        fill_rs_send(sizes);
        res.reps = a.reps;
        std::vector<double> ag_ns, wait_ns, rs_ns, route_ns;
        bool hidden_ok = true, ids_ok = true, w_ok = true, nan_ok = true, rs_ok = true;
        bool route_ok = true;
        int64_t selected = 0;

        std::vector<uint16_t> exp_hidden = ref_hidden(a, sizes);
        std::vector<int32_t> exp_ids = ref_ids(a, sizes);
        std::vector<float> exp_w = ref_weights(a, sizes);
        std::vector<uint16_t> exp_rs = ref_rs(a, sizes);

        deep_ep_agrs_tensor tensors[3];
        tensors[0] = {d_hidden_send, d_hidden_recv, a.hidden, DEEP_EP_AGRS_DTYPE_BF16};
        tensors[1] = {d_ids_send, d_ids_recv, a.topk, DEEP_EP_AGRS_DTYPE_INT32};
        tensors[2] = {d_w_send, d_w_recv, a.topk, DEEP_EP_AGRS_DTYPE_FP32};

        for (int rep = 0; rep < a.reps; ++rep) {
            cuda_ok(cudaEventRecord(ev0, stream), "record ev0");
            deep_ep_agrs_status st = deep_ep_agrs_all_gatherv(comm, stream, sizes.data(), world,
                                                              tensors, 3);
            cuda_ok(cudaEventRecord(ev1, stream), "record ev1");
            if (st != DEEP_EP_AGRS_OK) die(std::string("all_gatherv ") + arm + ": " + deep_ep_agrs_last_error());
            const auto t_wait0 = std::chrono::steady_clock::now();
            cuda_ok(cudaEventSynchronize(ev1), "sync ev1");
            const auto t_wait1 = std::chrono::steady_clock::now();

            /* local routing on the gathered ids (host side, deterministic) */
            std::vector<int32_t> ids_all((size_t)exp_ids.size(), 0);
            cuda_ok(cudaMemcpy(ids_all.data(), d_ids_recv, ids_all.size() * 4, cudaMemcpyDeviceToHost),
                    "memcpy ids_recv");
            const int32_t local_experts = a.experts / world;
            std::vector<int32_t> offsets((size_t)local_experts + 1, 0);
            std::vector<int32_t> rows((size_t)ids_all.size() / (size_t)a.topk * (size_t)a.topk, -1);
            std::vector<int32_t> slots(rows.size(), -1);
            std::vector<float> rw(rows.size(), 0.0f);
            deep_ep_agrs_route_args ra;
            std::memset(&ra, 0, sizeof(ra));
            ra.num_tokens_total = (int32_t)(exp_ids.size() / (size_t)a.topk);
            ra.num_topk = a.topk;
            ra.num_experts = a.experts;
            ra.world = world;
            ra.rank = rank;
            ra.topk_ids = ids_all.data();
            deep_ep_agrs_route_stats rs_st;
            const auto t_r0 = std::chrono::steady_clock::now();
            st = deep_ep_agrs_route_local(&ra, offsets.data(), rows.data(), slots.data(), rw.data(), &rs_st);
            const auto t_r1 = std::chrono::steady_clock::now();
            if (st != DEEP_EP_AGRS_OK) die(std::string("route_local: ") + deep_ep_agrs_last_error());
            selected = rs_st.num_rows_selected;

            /* Collect every rank's selected count over the same comm. Only the
             * first element of the send buffer is transmitted (cols=1, one row
             * per rank), so it must carry THIS rank's scalar; the earlier
             * version sent element 0 of a per-rank array, which only rank 0 set
             * (measured on a B200 host 2026-10-12: u_route_invariant=0 on all ranks). */
            int32_t cnt = (int32_t)selected;
            cuda_ok(cudaMemcpy(d_cnt_send, &cnt, 4, cudaMemcpyHostToDevice), "memcpy cnt_send");
            std::vector<int32_t> cnt_sizes((size_t)world, 1);
            deep_ep_agrs_tensor cnt_t = {d_cnt_send, d_cnt_recv, 1, DEEP_EP_AGRS_DTYPE_INT32};
            st = deep_ep_agrs_all_gatherv(comm, stream, cnt_sizes.data(), world, &cnt_t, 1);
            if (st != DEEP_EP_AGRS_OK) die(std::string("all_gatherv counts: ") + deep_ep_agrs_last_error());

            cuda_ok(cudaEventRecord(ev2, stream), "record ev2");
            st = deep_ep_agrs_reduce_scatter_sum(comm, stream, sizes.data(), world, a.hidden,
                                                 d_rs_send, d_rs_recv, DEEP_EP_AGRS_DTYPE_BF16);
            cuda_ok(cudaEventRecord(ev3, stream), "record ev3");
            if (st != DEEP_EP_AGRS_OK) die(std::string("reduce_scatter_sum ") + arm + ": " + deep_ep_agrs_last_error());
            cuda_ok(cudaStreamSynchronize(stream), "stream sync");

            float ms = 0.0f;
            cuda_ok(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed ag");
            ag_ns.push_back((double)ms * 1e6);
            cuda_ok(cudaEventElapsedTime(&ms, ev2, ev3), "elapsed rs");
            rs_ns.push_back((double)ms * 1e6);
            wait_ns.push_back(std::chrono::duration<double, std::nano>(t_wait1 - t_wait0).count());
            route_ns.push_back(std::chrono::duration<double, std::nano>(t_r1 - t_r0).count());

            /* ---- verification (last rep decides the boolean; all reps must pass) ---- */
            std::vector<uint16_t> got_hidden(exp_hidden.size(), 0);
            cuda_ok(cudaMemcpy(got_hidden.data(), d_hidden_recv, got_hidden.size() * 2,
                               cudaMemcpyDeviceToHost), "memcpy hidden_recv");
            if (std::memcmp(got_hidden.data(), exp_hidden.data(), exp_hidden.size() * 2) != 0) hidden_ok = false;
            for (size_t i = 0; i < got_hidden.size(); ++i) {
                const float f = bf16_to_f32(got_hidden[i]);
                if (!std::isfinite(f)) nan_ok = false;
            }
            std::vector<int32_t> got_ids(exp_ids.size(), 0);
            cuda_ok(cudaMemcpy(got_ids.data(), d_ids_recv, got_ids.size() * 4, cudaMemcpyDeviceToHost),
                    "memcpy ids_recv check");
            if (std::memcmp(got_ids.data(), exp_ids.data(), exp_ids.size() * 4) != 0) ids_ok = false;
            std::vector<float> got_w(exp_w.size(), 0.0f);
            cuda_ok(cudaMemcpy(got_w.data(), d_w_recv, got_w.size() * 4, cudaMemcpyDeviceToHost),
                    "memcpy w_recv");
            if (std::memcmp(got_w.data(), exp_w.data(), exp_w.size() * 4) != 0) w_ok = false;
            std::vector<uint16_t> got_rs(exp_rs.size(), 0);
            cuda_ok(cudaMemcpy(got_rs.data(), d_rs_recv, got_rs.size() * 2, cudaMemcpyDeviceToHost),
                    "memcpy rs_recv");
            if (std::memcmp(got_rs.data(), exp_rs.data(), exp_rs.size() * 2) != 0) rs_ok = false;
            for (size_t i = 0; i < got_rs.size(); ++i) {
                if (!std::isfinite(bf16_to_f32(got_rs[i]))) nan_ok = false;
            }
            std::vector<int32_t> cnt_all((size_t)world, 0);
            cuda_ok(cudaMemcpy(cnt_all.data(), d_cnt_recv, cnt_all.size() * 4, cudaMemcpyDeviceToHost),
                    "memcpy cnt_recv");
            int64_t sum = 0;
            for (int r = 0; r < world; ++r) sum += cnt_all[(size_t)r];
            const int64_t want = (int64_t)ra.num_tokens_total * a.topk;
            if (rank == 0 && sum != want) {
                std::printf("[route-c0] route invariant FAIL sum=%lld want=%lld\n", (long long)sum,
                            (long long)want);
            }
            if (sum != want) route_ok = false;
            std::fflush(stdout);
        }

        res.ag_hidden_exact = hidden_ok;
        res.ag_ids_exact = ids_ok;
        res.ag_weights_exact = w_ok;
        res.no_nan = nan_ok;
        res.rs_sum_exact = rs_ok;
        res.route_invariant = route_ok;
        res.selected = selected;
        res.med_ag_ns = median(ag_ns);
        res.med_wait_ns = median(wait_ns);
        res.med_rs_ns = median(rs_ns);
        res.med_route_ns = median(route_ns);
        return res;
    };

    /* ---- G-C3: capture the same AG+RS pair, replay, compare ---- */
    int captures = 0;
    int launches = 0;
    int illegal = 0;
    std::string graph_reason = "not_attempted";
    double graph_ns = 0.0;

    bool graph_output_exact = false;
    auto capture_error_is_illegal = [](cudaError_t e) {
        return e == cudaErrorStreamCaptureUnsupported || e == cudaErrorStreamCaptureInvalidated ||
               e == cudaErrorStreamCaptureUnjoined || e == cudaErrorStreamCaptureImplicit;
    };
    auto abort_capture = [&]() {
        cudaGraph_t g = nullptr;
        cudaStreamEndCapture(cap_stream, &g);
        if (g != nullptr) cudaGraphDestroy(g);
    };

    /* Capture the AG+RS pair on a side stream, then exchange capture status
     * eagerly BEFORE any graph launch: a captured NCCL graph launched on a
     * subset of ranks would block until the job timeout. Every rank reaches
     * the status all-gather whether or not its own capture succeeded. */
    auto graph_arm = [&](const std::vector<int>& sizes) {
        if (a.no_graph) { graph_reason = "disabled_by_flag"; return; }
        /* The captured RS must see the send payload for THESE sizes. */
        fill_rs_send(sizes);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        cudaError_t e = cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal);
        if (e != cudaSuccess) {
            graph_reason = std::string("begin_capture:") + cudaGetErrorString(e);
            if (capture_error_is_illegal(e)) illegal = 1;
        } else {
            deep_ep_agrs_tensor tensors[3];
            tensors[0] = {d_hidden_send, d_hidden_recv, a.hidden, DEEP_EP_AGRS_DTYPE_BF16};
            tensors[1] = {d_ids_send, d_ids_recv, a.topk, DEEP_EP_AGRS_DTYPE_INT32};
            tensors[2] = {d_w_send, d_w_recv, a.topk, DEEP_EP_AGRS_DTYPE_FP32};
            deep_ep_agrs_status st = deep_ep_agrs_all_gatherv(comm, cap_stream, sizes.data(),
                                                              world, tensors, 3);
            if (st != DEEP_EP_AGRS_OK) {
                abort_capture();
                graph_reason = std::string("capture_ag_error:") + deep_ep_agrs_last_error();
            } else {
                st = deep_ep_agrs_reduce_scatter_sum(comm, cap_stream, sizes.data(), world,
                                                     a.hidden, d_rs_send, d_rs_recv,
                                                     DEEP_EP_AGRS_DTYPE_BF16);
                if (st != DEEP_EP_AGRS_OK) {
                    abort_capture();
                    graph_reason = std::string("capture_rs_error:") + deep_ep_agrs_last_error();
                } else {
                    e = cudaStreamEndCapture(cap_stream, &graph);
                    if (e != cudaSuccess) {
                        graph = nullptr;
                        graph_reason = std::string("end_capture:") + cudaGetErrorString(e);
                        if (capture_error_is_illegal(e)) illegal = 1;
                    } else {
                        captures = 1;
                        graph_reason = "captured";
                        /* CUDA 13 signature: (exec, graph, flags). */
                        e = cudaGraphInstantiate(&exec, graph, 0);
                        if (e != cudaSuccess) {
                            graph_reason = std::string("instantiate:") + cudaGetErrorString(e);
                            cudaGraphDestroy(graph);
                            graph = nullptr;
                        }
                    }
                }
            }
        }

        /* Capture-status exchange (all ranks, always). */
        int32_t flag = captures;
        cuda_ok(cudaMemcpy(d_cnt_send, &flag, 4, cudaMemcpyHostToDevice), "memcpy capture flag");
        std::vector<int32_t> one_sizes((size_t)world, 1);
        deep_ep_agrs_tensor flag_t = {d_cnt_send, d_cnt_recv, 1, DEEP_EP_AGRS_DTYPE_INT32};
        deep_ep_agrs_status fs = deep_ep_agrs_all_gatherv(comm, stream, one_sizes.data(), world,
                                                          &flag_t, 1);
        if (fs != DEEP_EP_AGRS_OK) {
            if (exec != nullptr) cudaGraphExecDestroy(exec);
            if (graph != nullptr) cudaGraphDestroy(graph);
            graph_reason = std::string("capture_status_ag_error:") + deep_ep_agrs_last_error();
            return;
        }
        cuda_ok(cudaStreamSynchronize(stream), "sync capture flags");
        std::vector<int32_t> flags((size_t)world, 0);
        cuda_ok(cudaMemcpy(flags.data(), d_cnt_recv, flags.size() * 4, cudaMemcpyDeviceToHost),
                "memcpy capture flags");
        int refused_peers = 0;
        for (int r = 0; r < world; ++r) {
            if (flags[(size_t)r] == 0) refused_peers += 1;
        }
        if (refused_peers != 0) {
            if (exec != nullptr) cudaGraphExecDestroy(exec);
            if (graph != nullptr) cudaGraphDestroy(graph);
            graph_reason = "peer_refused_capture_no_launch";
            return; /* captures keeps the partial signal: the aggregator FAILs it */
        }

        cuda_ok(cudaEventRecord(ev0, cap_stream), "record graph ev0");
        e = cudaGraphLaunch(exec, cap_stream);
        if (e != cudaSuccess) {
            graph_reason = std::string("launch:") + cudaGetErrorString(e);
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            return;
        }
        cuda_ok(cudaEventRecord(ev1, cap_stream), "record graph ev1");
        cuda_ok(cudaStreamSynchronize(cap_stream), "graph sync");
        float ms = 0.0f;
        cuda_ok(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed graph");
        graph_ns = (double)ms * 1e6;
        launches = 1;
        graph_reason = "captured";
        /* The replay must reproduce the eager wire result byte for byte. */
        const std::vector<uint16_t> exp_hidden = ref_hidden(a, sizes);
        const std::vector<uint16_t> exp_rs = ref_rs(a, sizes);
        std::vector<uint16_t> got_hidden(exp_hidden.size(), 0);
        std::vector<uint16_t> got_rs(exp_rs.size(), 0);
        cuda_ok(cudaMemcpy(got_hidden.data(), d_hidden_recv, got_hidden.size() * 2,
                           cudaMemcpyDeviceToHost), "graph memcpy hidden");
        cuda_ok(cudaMemcpy(got_rs.data(), d_rs_recv, got_rs.size() * 2, cudaMemcpyDeviceToHost),
                "graph memcpy rs");
        graph_output_exact =
            std::memcmp(got_hidden.data(), exp_hidden.data(), exp_hidden.size() * 2) == 0 &&
            std::memcmp(got_rs.data(), exp_rs.data(), exp_rs.size() * 2) == 0;
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    };

    ArmResult r_u = run_arm("uniform", sizes_u);
    ArmResult r_v = run_arm("variable", sizes_v);
    graph_arm(sizes_u);

    /* ---- rank report ---- */
    const bool hard_ok = r_u.ag_hidden_exact && r_u.ag_ids_exact && r_u.ag_weights_exact &&
                         r_u.no_nan && r_u.rs_sum_exact && r_u.route_invariant &&
                         r_v.ag_hidden_exact && r_v.no_nan && r_v.rs_sum_exact;
    const bool graph_ok = (captures >= 1 && illegal == 0 && graph_output_exact);
    const bool graph_refused = (captures == 0 && illegal == 0);
    const std::string report = a.out + "/rank" + std::to_string(rank) + ".txt";
    FILE* f = std::fopen(report.c_str(), "w");
    if (f == nullptr) die("cannot write " + report);
    std::fprintf(f, "rank\t%d\n", rank);
    std::fprintf(f, "world\t%d\n", world);
    std::fprintf(f, "tokens\t%d\n", a.tokens);
    std::fprintf(f, "hidden\t%d\n", a.hidden);
    std::fprintf(f, "experts\t%d\n", a.experts);
    std::fprintf(f, "topk\t%d\n", a.topk);
    std::fprintf(f, "reps\t%d\n", a.reps);
    std::fprintf(f, "nccl_version\t%d\n", nccl_version);
    std::fprintf(f, "u_ag_hidden_exact\t%d\n", r_u.ag_hidden_exact ? 1 : 0);
    std::fprintf(f, "u_ag_ids_exact\t%d\n", r_u.ag_ids_exact ? 1 : 0);
    std::fprintf(f, "u_ag_weights_exact\t%d\n", r_u.ag_weights_exact ? 1 : 0);
    std::fprintf(f, "u_no_nan\t%d\n", r_u.no_nan ? 1 : 0);
    std::fprintf(f, "u_rs_sum_exact\t%d\n", r_u.rs_sum_exact ? 1 : 0);
    std::fprintf(f, "u_route_invariant\t%d\n", r_u.route_invariant ? 1 : 0);
    std::fprintf(f, "u_selected\t%lld\n", (long long)r_u.selected);
    std::fprintf(f, "u_seg_coll_ag_ns\t%.0f\n", r_u.med_ag_ns);
    std::fprintf(f, "u_ep_wait_ns\t%.0f\n", r_u.med_wait_ns);
    std::fprintf(f, "u_seg_coll_rs_ns\t%.0f\n", r_u.med_rs_ns);
    std::fprintf(f, "u_route_ns\t%.0f\n", r_u.med_route_ns);
    std::fprintf(f, "v_ag_hidden_exact\t%d\n", r_v.ag_hidden_exact ? 1 : 0);
    std::fprintf(f, "v_ag_ids_exact\t%d\n", r_v.ag_ids_exact ? 1 : 0);
    std::fprintf(f, "v_no_nan\t%d\n", r_v.no_nan ? 1 : 0);
    std::fprintf(f, "v_rs_sum_exact\t%d\n", r_v.rs_sum_exact ? 1 : 0);
    std::fprintf(f, "v_seg_coll_ag_ns\t%.0f\n", r_v.med_ag_ns);
    std::fprintf(f, "v_ep_wait_ns\t%.0f\n", r_v.med_wait_ns);
    std::fprintf(f, "v_seg_coll_rs_ns\t%.0f\n", r_v.med_rs_ns);
    std::fprintf(f, "captures\t%d\n", captures);
    std::fprintf(f, "launches\t%d\n", launches);
    std::fprintf(f, "illegal\t%d\n", illegal);
    std::fprintf(f, "graph_ns\t%.0f\n", graph_ns);
    std::fprintf(f, "graph_reason\t%s\n", graph_reason.c_str());
    std::fprintf(f, "graph_output_exact\t%d\n", graph_output_exact ? 1 : 0);
    std::fprintf(f, "hard_ok\t%d\n", hard_ok ? 1 : 0);
    std::fprintf(f, "graph_ok\t%d\n", graph_ok ? 1 : 0);
    std::fprintf(f, "verdict\t%s\n",
                 hard_ok ? (graph_ok ? "PASS" : (graph_refused ? "PASS_EAGER_FALLBACK" : "FAIL")) : "FAIL");
    std::fclose(f);

    std::printf("ROUTE_C0_RANK_DONE rank=%d hard_ok=%d graph_ok=%d captures=%d illegal=%d ag_ns=%.0f wait_ns=%.0f rs_ns=%.0f graph_ns=%.0f reason=%s\n",
                rank, hard_ok ? 1 : 0, graph_ok ? 1 : 0, captures, illegal, r_u.med_ag_ns,
                r_u.med_wait_ns, r_u.med_rs_ns, graph_ns, graph_reason.c_str());
    std::fflush(stdout);

    deep_ep_agrs_comm_destroy(comm);
    cudaFree(d_hidden_send); cudaFree(d_hidden_recv);
    cudaFree(d_ids_send); cudaFree(d_ids_recv);
    cudaFree(d_w_send); cudaFree(d_w_recv);
    cudaFree(d_rs_send); cudaFree(d_rs_recv);
    cudaFree(d_cnt_send); cudaFree(d_cnt_recv);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
    cudaStreamDestroy(stream);
    cudaStreamDestroy(cap_stream);
    /* Refused capture with a named reason is an accepted eager fallback for the
     * exit code (G-C3 is judged outside this driver); a captured-but-wrong
     * replay is not. */
    return (hard_ok && (graph_ok || graph_refused)) ? 0 : 1;
}
