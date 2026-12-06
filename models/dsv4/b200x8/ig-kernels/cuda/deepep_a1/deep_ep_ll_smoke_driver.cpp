// deep_ep_ll_smoke_driver.cpp -- A2.11 LL smoke driven ONLY through our
// InferGround C ABI (deep_ep_ll_*). No NVSHMEM header, no upstream header: the
// driver is a pure C-ABI consumer, which is the point of the gate.
//
// Scope: one create, one clean, one low_latency dispatch and one weighted
// combine at world = 2/4/8 (A2.0 new-container smoke at world=2, A2.2 at
// world=4, A2.3 at world=8), num_max=2, hidden 4096/7168, E_local =
// experts/world, QPs = E_local. It mirrors the P4 probe contract (job
// a measured run) so the results stay comparable: packed_recv_count per
// expert, IBGDA state, opt-in rc and cooperative occupancy.
//
// A2.1 replacement gate: combine == sum_k w[t][k] * expert_out[t][k]. With the
// identity expert function this is out[t] == sum_k w[t][k] * x_r[t]; the
// per-(t,k) weights are powers of two, never equal within a token, and never
// sum to topk, so an unweighted combine fails the gate.
//
// English-only code.
//
// Usage:
//   deep_ep_ll_smoke_driver --rank R --world W --dir DIR --out FILE
//       [--tokens 2] [--hidden 7168] [--experts 256] [--num-max 2] [--topk 2]
#include "deep_ep_cabi.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using bf16 = __nv_bfloat16;

struct Args {
    int rank = 0;
    int world = 2;
    int hidden = 7168;
    int experts = 256;
    int num_max = 2;
    int topk = 2;
    int tokens = 2;
    std::string dir = "/tmp/ll-cabi";
    std::string out = "/tmp/ll-cabi/rank0.json";
};

bool parse_args(int argc, char** argv, Args* a) {
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (k == "--rank") a->rank = std::atoi(next().c_str());
        else if (k == "--world") a->world = std::atoi(next().c_str());
        else if (k == "--hidden") a->hidden = std::atoi(next().c_str());
        else if (k == "--experts") a->experts = std::atoi(next().c_str());
        else if (k == "--num-max") a->num_max = std::atoi(next().c_str());
        else if (k == "--topk") a->topk = std::atoi(next().c_str());
        else if (k == "--tokens") a->tokens = std::atoi(next().c_str());
        else if (k == "--dir") a->dir = next();
        else if (k == "--out") a->out = next();
        else { std::fprintf(stderr, "unknown arg: %s\n", k.c_str()); return false; }
    }
    // A2.11 world sweep: the same smoke runs at world=2/4/8. Validate the
    // upstream low-latency constraints instead of pinning world=2.
    //   * every rank must pick the same num_max and (ranks*num_max) % 4 == 0;
    //   * tokens must fit num_max (LL decode bound);
    //   * experts must divide by world (contiguous ownership) and by topk
    //     (the generated expert ids are off + k*step with step = experts/topk).
    if (a->world < 2 || a->experts <= 0 || a->hidden <= 0 || a->topk < 1 ||
        a->tokens < 1 || a->num_max < 1) {
        std::fprintf(stderr, "bad args world=%d experts=%d hidden=%d topk=%d tokens=%d num_max=%d\n",
                     a->world, a->experts, a->hidden, a->topk, a->tokens, a->num_max);
        return false;
    }
    if (a->tokens > a->num_max) {
        std::fprintf(stderr, "tokens=%d exceeds num_max=%d (LL decode bound)\n", a->tokens, a->num_max);
        return false;
    }
    if ((a->world * a->num_max) % 4 != 0) {
        std::fprintf(stderr, "world*num_max=%d not divisible by 4 (upstream TMA constraint)\n",
                     a->world * a->num_max);
        return false;
    }
    if (a->experts % a->world != 0 || a->experts % a->topk != 0) {
        std::fprintf(stderr, "experts=%d must divide world=%d and topk=%d\n",
                     a->experts, a->world, a->topk);
        return false;
    }
    return true;
}

uint16_t float_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_bits_to_float(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bf16 make_bf16(uint16_t bits) {
    bf16 v;
    std::memcpy(&v, &bits, sizeof(bits));
    return v;
}

uint16_t bits_of_bf16(bf16 v) {
    uint16_t b;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

struct Report {
    Args a;
    int sm_count = 0;
    int clean_rc = -999, dispatch_rc = -999, combine_rc = -999, destroy_rc = -999;
    int ibgda_rc = -999;
    int num_rc_per_pe = -1, npes = -1, peer_p2p_0 = -1, peer_p2p_1 = -1;
    int optin_smem = -1, guard_threads = -1, occupancy_blocks = -1, guard_grid = -1;
    int guard_sms = -1, guard_rc = -999;
    int counts_ok = 0;
    int combine_ok = 0;
    double combine_max_abs = -1.0, combine_rel_max = -1.0;
    int combine_exact = 0, combine_total = 0;
    int shape_num_tokens = -1, shape_hidden = -1, shape_num_topk = -1, shape_e_local = -1;
    long long rdma_bytes = -1;
    std::string error = "ok";
};

void write_report(const Report& r) {
    FILE* f = std::fopen(r.a.out.c_str(), "w");
    if (f == nullptr) return;
    std::fprintf(f,
        "{\"rank\":%d,\"world\":%d,\"hidden\":%d,\"experts\":%d,\"num_max\":%d,\"topk\":%d,\"tokens\":%d,"
        "\"abi\":\"ig-ll-cabi\",\"combine_gate\":\"sum_w_x\",\"rdma_bytes\":%lld,\"sm_count\":%d,"
        "\"optin_smem\":%d,\"guard_threads\":%d,\"occupancy_blocks\":%d,\"guard_grid\":%d,"
        "\"guard_sms\":%d,\"guard_rc\":%d,"
        "\"ibgda_rc\":%d,\"num_rc_per_pe\":%d,\"npes\":%d,\"peer_p2p_0\":%d,\"peer_p2p_1\":%d,"
        "\"clean_rc\":%d,\"dispatch_rc\":%d,\"combine_rc\":%d,\"destroy_rc\":%d,"
        "\"counts_ok\":%d,\"combine_ok\":%d,\"combine_max_abs\":%.9g,\"combine_rel_max\":%.9g,"
        "\"combine_exact\":%d,\"combine_total\":%d,"
        "\"shape_num_tokens\":%d,\"shape_hidden\":%d,\"shape_num_topk\":%d,\"shape_e_local\":%d,"
        "\"error\":\"%s\",\"verdict\":\"%s\"}\n",
        r.a.rank, r.a.world, r.a.hidden, r.a.experts, r.a.num_max, r.a.topk, r.a.tokens,
        r.rdma_bytes, r.sm_count, r.optin_smem, r.guard_threads, r.occupancy_blocks, r.guard_grid,
        r.guard_sms, r.guard_rc, r.ibgda_rc, r.num_rc_per_pe, r.npes, r.peer_p2p_0, r.peer_p2p_1,
        r.clean_rc, r.dispatch_rc, r.combine_rc, r.destroy_rc,
        r.counts_ok, r.combine_ok, r.combine_max_abs, r.combine_rel_max,
        r.combine_exact, r.combine_total,
        r.shape_num_tokens, r.shape_hidden, r.shape_num_topk, r.shape_e_local,
        r.error.c_str(),
        (r.clean_rc == 0 && r.dispatch_rc == 0 && r.combine_rc == 0 && r.counts_ok == 1 &&
         r.combine_ok == 1 && r.guard_rc == 0 && r.ibgda_rc == 0 &&
         r.num_rc_per_pe >= r.a.experts / r.a.world) ? "PASS" : "FAIL");
    std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
    Report rep;
    if (!parse_args(argc, argv, &rep.a)) return 2;
    const Args& a = rep.a;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);

    cudaError_t ce = cudaSetDevice(0);
    if (ce != cudaSuccess) {
        rep.error = std::string("cudaSetDevice: ") + cudaGetErrorString(ce);
        write_report(rep);
        return 1;
    }

    deep_ep_ll_buffer* buf = nullptr;
    deep_ep_ll_handle* handle = nullptr;

    int64_t rdma_bytes = 0;
    if (deep_ep_ll_rdma_size_hint(a.num_max, a.hidden, a.world, a.experts, &rdma_bytes) != DEEP_EP_OK) {
        rep.error = std::string("rdma_size_hint: ") + deep_ep_ll_last_error();
        write_report(rep);
        return 1;
    }
    rep.rdma_bytes = static_cast<long long>(rdma_bytes);

    deep_ep_ll_init_args ia{};
    ia.rank = a.rank;
    ia.num_ranks = a.world;
    ia.device_id = 0;
    ia.num_experts = a.experts;
    ia.hidden = a.hidden;
    ia.num_max_dispatch_tokens_per_rank = a.num_max;
    ia.num_qps_per_rank = a.experts / a.world;
    ia.num_rdma_bytes = 0;
    ia.allow_nvlink_for_low_latency_mode = 1;
    ia.num_device_sms = 0;

    deep_ep_status st = deep_ep_ll_buffer_create(&ia, a.dir.c_str(), &buf);
    if (st != DEEP_EP_OK) {
        rep.error = std::string("buffer_create: ") + deep_ep_ll_last_error();
        write_report(rep);
        return 1;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) rep.sm_count = prop.multiProcessorCount;

    const int n = a.tokens, W = a.world * a.num_max, H = a.hidden, T = a.topk;
    const int e_local = a.experts / a.world;

    bf16* d_x = nullptr; int64_t* d_topk = nullptr; float* d_w = nullptr;
    bf16* d_rx = nullptr; int* d_src = nullptr; int64_t* d_lr = nullptr; int* d_cnt = nullptr;
    bf16* d_out = nullptr;
    bool alloc_ok = true;
    alloc_ok &= cudaMalloc(&d_x, (size_t)n * H * sizeof(bf16)) == cudaSuccess;
    alloc_ok &= cudaMalloc(&d_topk, (size_t)n * T * sizeof(int64_t)) == cudaSuccess;
    alloc_ok &= cudaMalloc(&d_w, (size_t)n * T * sizeof(float)) == cudaSuccess;
    alloc_ok &= cudaMalloc(&d_rx, (size_t)e_local * W * H * sizeof(bf16)) == cudaSuccess;
    alloc_ok &= cudaMalloc(&d_src, (size_t)e_local * W * sizeof(int)) == cudaSuccess;
    alloc_ok &= cudaMalloc(&d_lr, (size_t)e_local * a.world * sizeof(int64_t)) == cudaSuccess;
    alloc_ok &= cudaMalloc(&d_cnt, (size_t)e_local * sizeof(int)) == cudaSuccess;
    alloc_ok &= cudaMalloc(&d_out, (size_t)n * H * sizeof(bf16)) == cudaSuccess;
    if (!alloc_ok) {
        rep.error = "cudaMalloc failed";
        write_report(rep);
        return 1;
    }

    std::vector<bf16> hx((size_t)n * H);
    std::vector<float> hx_f((size_t)n * H);
    for (int t = 0; t < n; ++t) {
        for (int h = 0; h < H; ++h) {
            float v = 0.01f * static_cast<float>((a.rank * 37 + t * 101 + h) % 97) - 0.5f;
            uint16_t bits = float_to_bf16_bits(v);
            hx[(size_t)t * H + h] = make_bf16(bits);
            hx_f[(size_t)t * H + h] = bf16_bits_to_float(bits);
        }
    }
    cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(bf16), cudaMemcpyHostToDevice);

    // A2.11 weighted unit gate (replaces the A2.1 identity combine gate). The
    // LL combine contract is out[t][h] == sum_k w[t][k] * expert_out[t][k][h];
    // with the identity expert function expert_out == the dispatched x, so
    // out[t][h] == sum_k w[t][k] * x_r[t][h]. Expert ids are off(r,t) + k*step
    // so every token reaches topk distinct experts; the per-(t,k) weights are
    // 0.25 * 2^((t+k)%3) (powers of two, exact in bf16) and are never equal
    // within a token. This fails if the kernel ignores weights (then
    // out == topk*x) or reapplies one weight to every k.
    const int step = a.experts / T;
    auto expert_id = [&](int r, int t, int k) { return ((r * n + t) % step) + k * step; };
    auto weight_of = [&](int t, int k) { return 0.25f * static_cast<float>(1 << ((t + k) % 3)); };
    std::vector<int64_t> tk((size_t)n * T);
    std::vector<float> hw((size_t)n * T);
    std::vector<float> wsum(n, 0.0f);
    for (int t = 0; t < n; ++t)
        for (int k = 0; k < T; ++k) {
            tk[(size_t)t * T + k] = expert_id(a.rank, t, k);
            hw[(size_t)t * T + k] = weight_of(t, k);
            wsum[t] += hw[(size_t)t * T + k];
        }
    cudaMemcpy(d_topk, tk.data(), tk.size() * sizeof(int64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<int> expected(e_local, 0);
    for (int r = 0; r < a.world; ++r)
        for (int t = 0; t < n; ++t)
            for (int k = 0; k < T; ++k) {
                int e = expert_id(r, t, k);
                if (e / e_local == a.rank) expected[e % e_local] += 1;
            }

    cudaStream_t stream = nullptr;

    rep.clean_rc = (deep_ep_ll_clean_buffer(buf, stream) == DEEP_EP_OK) ? 0 : 1;
    if (rep.clean_rc == 0) {
        ce = cudaStreamSynchronize(stream);
        if (ce != cudaSuccess) { rep.clean_rc = static_cast<int>(ce); rep.error = "clean sync"; }
    } else {
        rep.error = std::string("clean: ") + deep_ep_ll_last_error();
    }

    deep_ep_ll_dispatch_out out{};
    out.packed_recv_x = d_rx;
    out.packed_recv_x_scales = nullptr;
    out.packed_recv_count = d_cnt;
    out.packed_recv_src_info = d_src;
    out.packed_recv_layout_range = d_lr;

    if (rep.clean_rc == 0) {
        rep.dispatch_rc =
            (deep_ep_ll_dispatch(buf, d_x, d_topk, n, T, 0, 0, 0, &handle, &out, stream) == DEEP_EP_OK)
                ? 0 : 1;
        if (rep.dispatch_rc != 0) rep.error = std::string("dispatch: ") + deep_ep_ll_last_error();
    }

    int32_t diag[4] = {-1, -1, -1, -1};
    st = deep_ep_ll_ibgda_diag(buf, diag);
    rep.ibgda_rc = (st == DEEP_EP_OK) ? 0 : static_cast<int>(st);
    rep.num_rc_per_pe = diag[0];
    rep.npes = diag[1];
    rep.peer_p2p_0 = diag[2];
    rep.peer_p2p_1 = diag[3];

    if (rep.dispatch_rc == 0) {
        deep_ep_ll_buffer_sync(buf);
        std::vector<int> cnt(e_local, -1);
        cudaMemcpy(cnt.data(), d_cnt, e_local * sizeof(int), cudaMemcpyDeviceToHost);
        rep.counts_ok = (cnt == expected) ? 1 : 0;
        if (!rep.counts_ok) {
            std::fprintf(stderr, "rank %d counts mismatch; got", a.rank);
            for (int i = 0; i < e_local; ++i) if (cnt[i]) std::fprintf(stderr, " e%d=%d", i, cnt[i]);
            std::fprintf(stderr, " expected");
            for (int i = 0; i < e_local; ++i) if (expected[i]) std::fprintf(stderr, " e%d=%d", i, expected[i]);
            std::fprintf(stderr, "\n");
        }

        cudaMemset(d_out, 0, (size_t)n * H * sizeof(bf16));
        rep.combine_rc =
            (deep_ep_ll_combine(buf, d_rx, d_topk, d_w, handle, n, T, 0, 0, 0, 0, d_out, stream) == DEEP_EP_OK)
                ? 0 : 1;
        if (rep.combine_rc != 0) rep.error = std::string("combine: ") + deep_ep_ll_last_error();

        deep_ep_ll_combine_guard_info(&rep.optin_smem, &rep.guard_threads, &rep.occupancy_blocks,
                                      &rep.guard_grid, &rep.guard_sms, &rep.guard_rc);

        deep_ep_ll_handle_get_shapes(handle, &rep.shape_num_tokens, &rep.shape_hidden,
                                     &rep.shape_num_topk, &rep.shape_e_local);
    }

    if (rep.combine_rc == 0) {
        std::vector<bf16> outv((size_t)n * H);
        cudaMemcpy(outv.data(), d_out, outv.size() * sizeof(bf16), cudaMemcpyDeviceToHost);
        double max_abs = 0.0, max_rel = 0.0;
        int exact = 0, total = 0, violations = 0;
        for (size_t i = 0; i < outv.size(); ++i) {
            const size_t t = i / static_cast<size_t>(H);
            float got = bf16_bits_to_float(bits_of_bf16(outv[i]));
            // Reference is the weighted sum rounded once to bf16, matching the
            // upstream combine accumulate-in-f32 then cast-to-output contract.
            float ref_f = wsum[t] * hx_f[i];
            float ref = bf16_bits_to_float(float_to_bf16_bits(ref_f));
            double d = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
            if (d > max_abs) max_abs = d;
            double r = (std::fabs(ref) > 1e-3) ? d / std::fabs(static_cast<double>(ref)) : 0.0;
            if (r > max_rel) max_rel = r;
            if (!((d <= 5e-3) || (std::fabs(ref) > 1e-3 && r <= 2e-2))) violations += 1;
            if (d == 0.0) exact += 1;
            total += 1;
        }
        rep.combine_max_abs = max_abs;
        rep.combine_rel_max = max_rel;
        rep.combine_exact = exact;
        rep.combine_total = total;
        rep.combine_ok = (violations == 0) ? 1 : 0;
    }

    deep_ep_ll_handle_destroy(handle);
    if (buf != nullptr) {
        rep.destroy_rc = (deep_ep_ll_buffer_destroy(buf) == DEEP_EP_OK) ? 0 : 1;
    }

    write_report(rep);
    std::printf("LLCABI rank=%d verdict=%s error=%s clean=%d dispatch=%d combine=%d counts_ok=%d "
                "combine_ok=%d guard_rc=%d optin=%d occ=%d grid=%d num_rc_per_pe=%d peer_p2p=(%d,%d) "
                "combine_exact=%d/%d\n",
                a.rank,
                (rep.clean_rc == 0 && rep.dispatch_rc == 0 && rep.combine_rc == 0 && rep.counts_ok &&
                 rep.combine_ok && rep.guard_rc == 0 && rep.ibgda_rc == 0) ? "PASS" : "FAIL",
                rep.error.c_str(), rep.clean_rc, rep.dispatch_rc, rep.combine_rc, rep.counts_ok,
                rep.combine_ok, rep.guard_rc, rep.optin_smem, rep.occupancy_blocks, rep.guard_grid,
                rep.num_rc_per_pe, rep.peer_p2p_0, rep.peer_p2p_1, rep.combine_exact,
                rep.combine_total);
    return 0;
}
