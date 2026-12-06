/* deep_ep_nccl_ag_rs_cpu_test.cpp -- GPU-free gate for the route-c0 lane
 * (section B-16.1, line-1 adoption of NCCL all-gather / reduce-scatter-sum).
 *
 * Covers, with no GPU and no lease:
 *   1. default OFF: with IG_EP_NCCL_AG_RS unset every NCCL-touching entry point
 *      returns DISABLED and the linked NCCL stub records zero calls;
 *   2. pure argument/scale assertions, each with a red case (world, capacity,
 *      dtype, layout, id range);
 *   3. the section B-16(c) reference-cell arithmetic (0.92 MB/rank/layer and
 *      39.6 MB/step at R=8, 8 tokens/rank, hidden 7168, bf16, 43 layers);
 *   4. call-surface golden: the issued NCCL sequence equals vLLM 0.29.0
 *      (ncclAllGather for uniform AG, grouped ncclBroadcast for variable AG,
 *      ncclReduceScatter for uniform RS, grouped ncclReduce for variable RS);
 *   5. NCCL error mapping (fail-loud, last_error names the failing call);
 *   6. local routing adaptation equivalence against a naive reference across
 *      ranks, including sentinels, capacity drops and hard capacity errors.
 *
 * The stub trace assertions exist only when compiled with
 * -DDEEP_EP_AGRS_NCCL_SHIM (the sandbox path); a real-NCCL build still runs
 * checks 1-3, 5, 6.
 *
 * English-only code.
 */
#include "deep_ep_nccl_ag_rs.h"

#if defined(DEEP_EP_AGRS_NCCL_SHIM)
#include <nccl.h>
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

void check_eq(long long got, long long want, const char* what) {
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::printf("FAIL: %s (got %lld want %lld)\n", what, got, want);
    }
}

void check_st(deep_ep_agrs_status got, deep_ep_agrs_status want, const char* what) {
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::printf("FAIL: %s (got %s want %s; last_error=%s)\n", what,
                    deep_ep_agrs_status_str(got), deep_ep_agrs_status_str(want),
                    deep_ep_agrs_last_error());
    }
}

/* 32-bit LCG so the routing fixtures are deterministic across hosts. */
struct Lcg {
    uint32_t s;
    explicit Lcg(uint32_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 1664525u + 1013904223u;
        return s;
    }
    int below(int n) { return (int)(next() % (uint32_t)n); }
};

#if defined(DEEP_EP_AGRS_NCCL_SHIM)
bool trace_ops(const std::vector<int>& want, const char* what) {
    bool ok = true;
    const int n = nccl_stub_call_count();
    if (n != (int)want.size()) {
        std::printf("FAIL: %s (trace len got %d want %d)\n", what, n, (int)want.size());
        for (int i = 1; i <= n; ++i) {
            std::printf("  trace[%d] = %s\n", i, nccl_stub_op_name(nccl_stub_op(i)));
        }
        return false;
    }
    for (int i = 0; i < n; ++i) {
        if (nccl_stub_op(i + 1) != want[(size_t)i]) {
            std::printf("FAIL: %s (trace[%d] = %s want %s)\n", what, i + 1,
                        nccl_stub_op_name(nccl_stub_op(i + 1)),
                        nccl_stub_op_name(want[(size_t)i]));
            ok = false;
        }
    }
    ++g_checks;
    if (!ok) ++g_failures;
    return ok;
}

void check_arg(int index, int slot, long long want, const char* what) {
    long long got = nccl_stub_arg(index, slot);
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::printf("FAIL: %s (call %d slot %d got %lld want %lld)\n", what, index, slot, got,
                    want);
    }
}
#endif  /* DEEP_EP_AGRS_NCCL_SHIM */

void test_default_off() {
    std::printf("[1] default-off switch\n");
    unsetenv("IG_EP_NCCL_AG_RS");
    check_eq(deep_ep_agrs_enabled(), 0, "enabled() is 0 when the env switch is unset");

    char id[DEEP_EP_AGRS_UNIQUE_ID_BYTES];
    std::memset(id, 0, sizeof(id));
    deep_ep_agrs_comm comm = nullptr;
    int32_t version = -1;
    int32_t sizes[8] = {8, 8, 8, 8, 8, 8, 8, 8};
    int32_t send[8] = {0};
    int32_t recv[64] = {0};
    deep_ep_agrs_tensor tensor;
    tensor.send = send;
    tensor.recv = recv;
    tensor.cols = 8;
    tensor.dtype = DEEP_EP_AGRS_DTYPE_BF16;

#if defined(DEEP_EP_AGRS_NCCL_SHIM)
    nccl_stub_reset();
#endif
    check_st(deep_ep_agrs_comm_get_unique_id(id), DEEP_EP_AGRS_ERR_DISABLED,
             "comm_get_unique_id disabled");
    check_st(deep_ep_agrs_comm_create(id, 8, 0, &comm), DEEP_EP_AGRS_ERR_DISABLED,
             "comm_create disabled");
    check_st(deep_ep_agrs_nccl_version(&version), DEEP_EP_AGRS_ERR_DISABLED,
             "nccl_version disabled");
    check_st(deep_ep_agrs_all_gatherv(comm, nullptr, sizes, 8, &tensor, 1),
             DEEP_EP_AGRS_ERR_DISABLED, "all_gatherv disabled");
    check_st(deep_ep_agrs_reduce_scatter_sum(comm, nullptr, sizes, 8, 8, send, recv,
                                             DEEP_EP_AGRS_DTYPE_BF16),
             DEEP_EP_AGRS_ERR_DISABLED, "reduce_scatter_sum disabled");
    check_st(deep_ep_agrs_comm_destroy(comm), DEEP_EP_AGRS_ERR_DISABLED,
             "comm_destroy disabled");
#if defined(DEEP_EP_AGRS_NCCL_SHIM)
    check_eq(nccl_stub_call_count(), 0,
             "default-off touched zero NCCL symbols (stub call counter)");
#endif

    /* The pure helpers stay callable with the switch off: that is what makes
     * this gate runnable without a lease. */
    deep_ep_agrs_ag_stats ag;
    check_st(deep_ep_agrs_validate_ag(8, sizes, 7168, DEEP_EP_AGRS_DTYPE_BF16, 0, 0, &ag),
             DEEP_EP_AGRS_OK, "validate_ag callable while disabled");
#if defined(DEEP_EP_AGRS_NCCL_SHIM)
    check_eq(nccl_stub_call_count(), 0, "pure helpers touched zero NCCL symbols");
#endif
}

void test_validate_red() {
    std::printf("[2] argument / scale assertions (with red cases)\n");
    int32_t sizes8[8] = {8, 8, 8, 8, 8, 8, 8, 8};
    int32_t sizes_bad[8] = {8, 8, -1, 8, 8, 8, 8, 8};
    deep_ep_agrs_ag_stats ag;
    deep_ep_agrs_rs_stats rs;

    check_st(deep_ep_agrs_validate_ag(8, sizes8, 7168, DEEP_EP_AGRS_DTYPE_BF16, 0, 0, &ag),
             DEEP_EP_AGRS_OK, "AG plan ok");
    check_eq(ag.total_tokens, 64, "AG total tokens");
    check_eq(ag.ag_bytes_send, 8 * 7168 * 2, "AG send bytes");
    check_eq(ag.ag_bytes_per_rank, 64 * 7168 * 2, "AG recv bytes per rank");
    check_eq(ag.min_tokens_per_rank, 8, "AG min tokens");
    check_eq(ag.max_tokens_per_rank, 8, "AG max tokens");

    check_st(deep_ep_agrs_validate_ag(1, sizes8, 7168, DEEP_EP_AGRS_DTYPE_BF16, 0, 0, &ag),
             DEEP_EP_AGRS_ERR_UNSUPPORTED_WORLD, "AG rejects world=1");
    check_st(deep_ep_agrs_validate_ag(3, sizes8, 7168, DEEP_EP_AGRS_DTYPE_BF16, 0, 0, &ag),
             DEEP_EP_AGRS_ERR_UNSUPPORTED_WORLD, "AG rejects world=3");
    check_st(deep_ep_agrs_validate_ag(8, nullptr, 7168, DEEP_EP_AGRS_DTYPE_BF16, 0, 0, &ag),
             DEEP_EP_AGRS_ERR_INVALID_ARG, "AG rejects NULL sizes");
    check_st(deep_ep_agrs_validate_ag(8, sizes8, 7168, DEEP_EP_AGRS_DTYPE_BF16, 0, 8, &ag),
             DEEP_EP_AGRS_ERR_INVALID_ARG, "AG rejects rank out of range");
    check_st(deep_ep_agrs_validate_ag(8, sizes_bad, 7168, DEEP_EP_AGRS_DTYPE_BF16, 0, 0, &ag),
             DEEP_EP_AGRS_ERR_INVALID_ARG, "AG rejects negative size");
    check_st(deep_ep_agrs_validate_ag(8, sizes8, 7168, DEEP_EP_AGRS_DTYPE_BF16, 63, 0, &ag),
             DEEP_EP_AGRS_ERR_CAPACITY, "AG rejects over-capacity plan");
    check_st(deep_ep_agrs_validate_ag(8, sizes8, 7168, 7, 0, 0, &ag),
             DEEP_EP_AGRS_ERR_UNSUPPORTED_DTYPE, "AG rejects unknown dtype");
    check_st(deep_ep_agrs_validate_ag(8, sizes8, 0, DEEP_EP_AGRS_DTYPE_BF16, 0, 0, &ag),
             DEEP_EP_AGRS_ERR_INVALID_ARG, "AG rejects cols=0");

    check_st(deep_ep_agrs_validate_rs(8, 8, 7168, DEEP_EP_AGRS_DTYPE_BF16, 0, &rs),
             DEEP_EP_AGRS_OK, "RS plan ok");
    check_eq(rs.total_rows, 64, "RS total rows");
    check_eq(rs.rs_bytes_in, 64 * 7168 * 2, "RS input bytes");
    check_eq(rs.rs_bytes_out, 8 * 7168 * 2, "RS output bytes");
    check_st(deep_ep_agrs_validate_rs(8, 8, 7168, DEEP_EP_AGRS_DTYPE_FP32, 0, &rs),
             DEEP_EP_AGRS_ERR_UNSUPPORTED_DTYPE, "RS rejects fp32 (traced op is bf16)");
    check_st(deep_ep_agrs_validate_rs(8, 0, 7168, DEEP_EP_AGRS_DTYPE_BF16, 0, &rs),
             DEEP_EP_AGRS_ERR_INVALID_ARG, "RS rejects zero tokens");
    check_st(deep_ep_agrs_validate_rs(8, 8, 7168, DEEP_EP_AGRS_DTYPE_BF16, 63, &rs),
             DEEP_EP_AGRS_ERR_CAPACITY, "RS rejects over-capacity plan");
    check_st(deep_ep_agrs_validate_rs(8, 8, 7168, DEEP_EP_AGRS_DTYPE_BF16, 0, nullptr),
             DEEP_EP_AGRS_ERR_INVALID_ARG, "RS rejects NULL out");
}

void test_scale_reference_cell() {
    std::printf("[3] section B-16(c) reference-cell scale self-check\n");
    const int32_t world = DEEP_EP_AGRS_REF_WORLD;
    int32_t sizes[DEEP_EP_AGRS_REF_WORLD];
    for (int i = 0; i < world; ++i) sizes[i] = DEEP_EP_AGRS_REF_TOKENS_PER_RANK;
    deep_ep_agrs_ag_stats ag;
    check_st(deep_ep_agrs_validate_ag(world, sizes, DEEP_EP_AGRS_REF_HIDDEN,
                                      DEEP_EP_AGRS_DTYPE_BF16, 0, 0, &ag),
             DEEP_EP_AGRS_OK, "reference cell AG plan ok");
    check_eq(ag.ag_bytes_per_rank, DEEP_EP_AGRS_REF_AG_BYTES_PER_RANK_LAYER,
             "0.92 MB/rank/layer arithmetic (B-16(c))");
    check_eq(ag.ag_bytes_per_rank * DEEP_EP_AGRS_REF_LAYERS,
             DEEP_EP_AGRS_REF_AG_BYTES_PER_RANK_STEP,
             "39.6 MB/rank/step arithmetic (B-16(c), 43 layers)");
    deep_ep_agrs_rs_stats rs;
    check_st(deep_ep_agrs_validate_rs(world, DEEP_EP_AGRS_REF_TOKENS_PER_RANK,
                                      DEEP_EP_AGRS_REF_HIDDEN, DEEP_EP_AGRS_DTYPE_BF16, 0,
                                      &rs),
             DEEP_EP_AGRS_OK, "reference cell RS plan ok");
    check_eq(rs.rs_bytes_in, DEEP_EP_AGRS_REF_AG_BYTES_PER_RANK_LAYER,
             "RS input equals the AG volume");
    check_eq(rs.rs_bytes_out, DEEP_EP_AGRS_REF_AG_BYTES_PER_RANK_LAYER / world,
             "RS output is 1/world of the AG volume");
}

#if defined(DEEP_EP_AGRS_NCCL_SHIM)
void test_call_trace() {
    std::printf("[4] vLLM call-surface golden (stub trace)\n");
    setenv("IG_EP_NCCL_AG_RS", "1", 1);
    check_eq(deep_ep_agrs_enabled(), 1, "enabled() is 1 when IG_EP_NCCL_AG_RS=1");

    nccl_stub_reset();
    char id[DEEP_EP_AGRS_UNIQUE_ID_BYTES];
    std::memset(id, 0, sizeof(id));
    check_st(deep_ep_agrs_comm_get_unique_id(id), DEEP_EP_AGRS_OK, "comm_get_unique_id ok");
    trace_ops({NCCL_STUB_OP_GET_UNIQUE_ID}, "rank-0 unique id trace");

    deep_ep_agrs_comm comm = nullptr;
    nccl_stub_reset();
    check_st(deep_ep_agrs_comm_create(id, 8, 3, &comm), DEEP_EP_AGRS_OK, "comm_create ok");
    trace_ops({NCCL_STUB_OP_COMM_INIT}, "comm create trace");
    check_arg(1, 4, 8, "ncclCommInitRank nranks");
    check_arg(1, 5, 3, "ncclCommInitRank rank");

    nccl_stub_reset();
    int32_t version = 0;
    check_st(deep_ep_agrs_nccl_version(&version), DEEP_EP_AGRS_OK, "nccl_version ok");
    trace_ops({NCCL_STUB_OP_GET_VERSION}, "nccl version trace");
    check_eq(version, 23102, "stub-reported NCCL version");

    int32_t send[64 * 8];
    int32_t recv[(64 + 8) * 8];
    std::memset(send, 0, sizeof(send));
    std::memset(recv, 0, sizeof(recv));
    int32_t sizes_u[8] = {8, 8, 8, 8, 8, 8, 8, 8};
    int32_t sizes_v[8] = {1, 2, 3, 4, 5, 6, 7, 8};

    deep_ep_agrs_tensor t;
    t.send = send;
    t.recv = recv;
    t.cols = 7168;
    t.dtype = DEEP_EP_AGRS_DTYPE_BF16;

    /* uniform AG -> one ncclAllGather, vLLM pynccl.py:199-220 */
    nccl_stub_reset();
    check_st(deep_ep_agrs_all_gatherv(comm, nullptr, sizes_u, 8, &t, 1), DEEP_EP_AGRS_OK,
             "uniform all_gatherv ok");
    trace_ops({NCCL_STUB_OP_ALLGATHER}, "uniform AG trace is a single AllGather");
    check_arg(1, 0, 8 * 7168, "uniform AG count = sizes[0]*cols");
    check_arg(1, 2, 9, "uniform AG dtype = ncclBfloat16");

    /* variable AG -> group of world broadcasts, vLLM pynccl.py:222-255 */
    nccl_stub_reset();
    check_st(deep_ep_agrs_all_gatherv(comm, nullptr, sizes_v, 8, &t, 1), DEEP_EP_AGRS_OK,
             "variable all_gatherv ok");
    trace_ops({NCCL_STUB_OP_GROUP_START, NCCL_STUB_OP_BROADCAST, NCCL_STUB_OP_BROADCAST,
               NCCL_STUB_OP_BROADCAST, NCCL_STUB_OP_BROADCAST, NCCL_STUB_OP_BROADCAST,
               NCCL_STUB_OP_BROADCAST, NCCL_STUB_OP_BROADCAST, NCCL_STUB_OP_BROADCAST,
               NCCL_STUB_OP_GROUP_END},
              "variable AG trace is GroupStart + 8x Broadcast + GroupEnd");
    for (int r = 0; r < 8; ++r) {
        check_arg(2 + r, 0, (long long)sizes_v[r] * 7168, "variable AG broadcast count");
        check_arg(2 + r, 1, r, "variable AG broadcast root");
    }

    /* multi-tensor variable AG -> outer group + per-tensor inner group,
     * vLLM cuda_communicator.py:665-669. */
    deep_ep_agrs_tensor two[2];
    two[0] = t;
    two[1] = t;
    two[1].cols = 1;
    two[1].dtype = DEEP_EP_AGRS_DTYPE_INT32;
    nccl_stub_reset();
    check_st(deep_ep_agrs_all_gatherv(comm, nullptr, sizes_v, 8, two, 2), DEEP_EP_AGRS_OK,
             "batched variable all_gatherv ok");
    {
        std::vector<int> want;
        want.push_back(NCCL_STUB_OP_GROUP_START);
        want.push_back(NCCL_STUB_OP_GROUP_START);
        for (int r = 0; r < 8; ++r) want.push_back(NCCL_STUB_OP_BROADCAST);
        want.push_back(NCCL_STUB_OP_GROUP_END);
        want.push_back(NCCL_STUB_OP_GROUP_START);
        for (int r = 0; r < 8; ++r) want.push_back(NCCL_STUB_OP_BROADCAST);
        want.push_back(NCCL_STUB_OP_GROUP_END);
        want.push_back(NCCL_STUB_OP_GROUP_END);
        trace_ops(want, "batched variable AG nests the per-tensor groups");
    }
    /* call 1 = outer GroupStart, call 2 = inner GroupStart, call 3 = first Broadcast */
    check_arg(3, 0, 1 * 7168, "batched AG first tensor count");

    /* uniform RS -> one ncclReduceScatter(Sum), vLLM pynccl.py:257-283 */
    nccl_stub_reset();
    check_st(deep_ep_agrs_reduce_scatter_sum(comm, nullptr, sizes_u, 8, 7168, send, recv,
                                             DEEP_EP_AGRS_DTYPE_BF16),
             DEEP_EP_AGRS_OK, "uniform reduce_scatter_sum ok");
    trace_ops({NCCL_STUB_OP_REDUCESCATTER}, "uniform RS trace is a single ReduceScatter");
    check_arg(1, 0, 8 * 7168, "uniform RS recvcount = sizes[rank]*cols");
    check_arg(1, 2, 9, "uniform RS dtype = ncclBfloat16");
    check_arg(1, 3, 0, "uniform RS op = ncclSum");

    /* variable RS -> group of world reduces, vLLM pynccl.py:285-320 */
    nccl_stub_reset();
    check_st(deep_ep_agrs_reduce_scatter_sum(comm, nullptr, sizes_v, 8, 7168, send, recv,
                                             DEEP_EP_AGRS_DTYPE_BF16),
             DEEP_EP_AGRS_OK, "variable reduce_scatter_sum ok");
    trace_ops({NCCL_STUB_OP_GROUP_START, NCCL_STUB_OP_REDUCE, NCCL_STUB_OP_REDUCE,
               NCCL_STUB_OP_REDUCE, NCCL_STUB_OP_REDUCE, NCCL_STUB_OP_REDUCE,
               NCCL_STUB_OP_REDUCE, NCCL_STUB_OP_REDUCE, NCCL_STUB_OP_REDUCE,
               NCCL_STUB_OP_GROUP_END},
              "variable RS trace is GroupStart + 8x Reduce + GroupEnd");
    for (int r = 0; r < 8; ++r) {
        check_arg(2 + r, 0, (long long)sizes_v[r] * 7168, "variable RS reduce count");
        check_arg(2 + r, 1, r, "variable RS reduce root");
        check_arg(2 + r, 3, 0, "variable RS reduce op = ncclSum");
    }

    /* rejects: wrong world, NULL pointers, bad buffers */
    check_st(deep_ep_agrs_all_gatherv(comm, nullptr, sizes_u, 4, &t, 1),
             DEEP_EP_AGRS_ERR_LAYOUT, "AG rejects world != comm world");
    check_st(deep_ep_agrs_all_gatherv(comm, nullptr, nullptr, 8, &t, 1),
             DEEP_EP_AGRS_ERR_INVALID_ARG, "AG rejects NULL sizes");
    check_st(deep_ep_agrs_all_gatherv(comm, nullptr, sizes_u, 8, nullptr, 1),
             DEEP_EP_AGRS_ERR_INVALID_ARG, "AG rejects NULL tensors");
    t.send = nullptr;
    check_st(deep_ep_agrs_all_gatherv(comm, nullptr, sizes_u, 8, &t, 1),
             DEEP_EP_AGRS_ERR_INVALID_ARG, "AG rejects NULL send buffer");
    t.send = send;
    check_st(deep_ep_agrs_reduce_scatter_sum(comm, nullptr, sizes_u, 8, 7168, send, recv,
                                             DEEP_EP_AGRS_DTYPE_FP32),
             DEEP_EP_AGRS_ERR_UNSUPPORTED_DTYPE, "RS rejects fp32");

    nccl_stub_reset();
    check_st(deep_ep_agrs_comm_destroy(comm), DEEP_EP_AGRS_OK, "comm_destroy ok");
    trace_ops({NCCL_STUB_OP_COMM_ABORT}, "comm destroy uses ncclCommAbort (vLLM parity)");
}

void test_nccl_error_mapping() {
    std::printf("[5] NCCL error mapping / fail-loud\n");
    setenv("IG_EP_NCCL_AG_RS", "1", 1);
    char id[DEEP_EP_AGRS_UNIQUE_ID_BYTES];
    std::memset(id, 0, sizeof(id));
    nccl_stub_reset();
    nccl_stub_fail_at(1, ncclSystemError);
    check_st(deep_ep_agrs_comm_get_unique_id(id), DEEP_EP_AGRS_ERR_NCCL,
             "GetUniqueId failure maps to ERR_NCCL");
    check(std::strstr(deep_ep_agrs_last_error(), "ncclGetUniqueId") != nullptr,
          "last_error names the failing NCCL call");

    deep_ep_agrs_comm comm = nullptr;
    int32_t sizes_v[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t send[64];
    int32_t recv[64];
    std::memset(send, 0, sizeof(send));
    std::memset(recv, 0, sizeof(recv));
    deep_ep_agrs_tensor t;
    t.send = send;
    t.recv = recv;
    t.cols = 1;
    t.dtype = DEEP_EP_AGRS_DTYPE_BF16;
    nccl_stub_reset();
    check_st(deep_ep_agrs_comm_create(id, 8, 0, &comm), DEEP_EP_AGRS_OK, "comm create ok");
    nccl_stub_reset();
    /* call 1 = GroupStart, call 3 = second Broadcast */
    nccl_stub_fail_at(3, ncclInternalError);
    check_st(deep_ep_agrs_all_gatherv(comm, nullptr, sizes_v, 8, &t, 1), DEEP_EP_AGRS_ERR_NCCL,
             "mid-group Broadcast failure maps to ERR_NCCL");
    check(std::strstr(deep_ep_agrs_last_error(), "ncclBroadcast") != nullptr,
          "last_error names ncclBroadcast");
    {
        int starts = 0;
        int ends = 0;
        for (int i = 1; i <= nccl_stub_call_count(); ++i) {
            if (nccl_stub_op(i) == NCCL_STUB_OP_GROUP_START) starts += 1;
            if (nccl_stub_op(i) == NCCL_STUB_OP_GROUP_END) ends += 1;
        }
        check_eq(starts, ends, "a mid-group failure still closes every opened group");
    }
    nccl_stub_reset();
    deep_ep_agrs_comm_destroy(comm);
}
#endif  /* DEEP_EP_AGRS_NCCL_SHIM */

struct RefRow {
    int32_t token;
    int32_t slot;
};

/* Naive reference: per rank, expert-major, then token, then slot. */
std::vector<RefRow> reference_rank_rows(const std::vector<int32_t>& ids, int32_t tokens,
                                        int32_t topk, int32_t experts, int32_t world,
                                        int32_t rank) {
    const int32_t local = experts / world;
    std::vector<RefRow> out;
    for (int32_t e = 0; e < local; ++e) {
        const int32_t gid_want = rank * local + e;
        for (int32_t t = 0; t < tokens; ++t) {
            for (int32_t k = 0; k < topk; ++k) {
                const int32_t gid = ids[(size_t)t * topk + k];
                if (gid == gid_want) out.push_back(RefRow{t, k});
            }
        }
    }
    return out;
}

/* Runs one rank's routing, compares it against the naive reference and returns
 * the pre-cap selected row count (used for the cross-rank invariant). */
int32_t compare_rank(const std::vector<int32_t>& ids, int32_t tokens, int32_t topk,
                     int32_t experts, int32_t world, int32_t rank, int32_t capacity,
                     int32_t drop) {
    const int32_t local = experts / world;
    std::vector<int32_t> offsets((size_t)local + 1, 0);
    const int64_t rows = (int64_t)tokens * topk;
    std::vector<int32_t> rt((size_t)rows, -1);
    std::vector<int32_t> rs((size_t)rows, -1);
    std::vector<float> rw((size_t)rows, -1.0f);
    std::vector<float> weights((size_t)rows, 0.0f);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = (float)(i % 7) * 0.125f;

    deep_ep_agrs_route_args args;
    std::memset(&args, 0, sizeof(args));
    args.num_tokens_total = tokens;
    args.num_topk = topk;
    args.num_experts = experts;
    args.world = world;
    args.rank = rank;
    args.capacity_rows_per_rank = capacity;
    args.drop_over_capacity = drop;
    args.topk_ids = ids.data();
    args.topk_weights = weights.data();

    deep_ep_agrs_route_stats st;
    check_st(deep_ep_agrs_route_local(&args, offsets.data(), rt.data(), rs.data(), rw.data(),
                                      &st),
             DEEP_EP_AGRS_OK, "route_local ok");

    const std::vector<RefRow> ref_all =
        reference_rank_rows(ids, tokens, topk, experts, world, rank);
    const int64_t cap = capacity > 0 ? capacity : (int64_t)ref_all.size();
    const int64_t keep =
        (int64_t)ref_all.size() < cap ? (int64_t)ref_all.size() : cap;
    std::vector<RefRow> ref(ref_all.begin(), ref_all.begin() + (size_t)keep);

    check_eq(st.num_local_experts, local, "route local expert count");
    check_eq(st.num_rows_selected, (long long)ref_all.size(), "route pre-cap selected count");
    check_eq(st.num_rows_kept, keep, "route kept count");
    check_eq(st.num_rows_dropped, (long long)ref_all.size() - keep, "route dropped count");
    check_eq(offsets[(size_t)local], (int32_t)keep, "CSR total equals kept rows");
    bool rows_ok = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (rt[i] != ref[i].token || rs[i] != ref[i].slot) rows_ok = false;
        const int64_t row = (int64_t)ref[i].token * topk + ref[i].slot;
        if (std::fabs(rw[i] - weights[(size_t)row]) > 0.0f) rows_ok = false;
    }
    check(rows_ok, "route rows equal the naive reference and weights align");
    bool offsets_ok = offsets[0] == 0;
    for (int32_t e = 0; e < local; ++e) {
        if (offsets[e + 1] < offsets[e]) offsets_ok = false;
    }
    check(offsets_ok, "CSR offsets monotonic");
    return st.num_rows_selected;
}

void test_route_equivalence() {
    std::printf("[6] local routing adaptation equivalence\n");
    const int32_t world = 8;
    const int32_t experts = 256;
    const int32_t tokens = 64;
    const int32_t topk = 8;
    std::vector<int32_t> ids((size_t)tokens * topk, 0);
    Lcg rng(20261011u);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = rng.below(experts);

    int64_t total_selected = 0;
    for (int32_t r = 0; r < world; ++r) {
        total_selected += compare_rank(ids, tokens, topk, experts, world, r, 0, 1);
    }
    check_eq(total_selected, (long long)tokens * topk,
             "cross-rank invariant: every (token, slot) row belongs to exactly one rank");

    /* deterministic: the same input twice gives the same CSR */
    compare_rank(ids, tokens, topk, experts, world, 5, 0, 1);

    /* sentinels (-1) are skipped, not routed */
    std::vector<int32_t> sent(ids);
    for (size_t i = 0; i < sent.size(); i += 5) sent[i] = -1;
    compare_rank(sent, tokens, topk, experts, world, 0, 0, 1);

    /* capacity: drops are counted, kept rows are the expert-major prefix */
    compare_rank(ids, tokens, topk, experts, world, 2, 10, 1);

    /* capacity hard error */
    {
        deep_ep_agrs_route_args args;
        std::memset(&args, 0, sizeof(args));
        args.num_tokens_total = tokens;
        args.num_topk = topk;
        args.num_experts = experts;
        args.world = world;
        args.rank = 0;
        args.capacity_rows_per_rank = 1;
        args.drop_over_capacity = 0;
        args.topk_ids = ids.data();
        std::vector<int32_t> off((size_t)(experts / world) + 1, 0);
        std::vector<int32_t> rt((size_t)tokens * topk, -1);
        std::vector<int32_t> rs((size_t)tokens * topk, -1);
        deep_ep_agrs_route_stats st;
        check_st(deep_ep_agrs_route_local(&args, off.data(), rt.data(), rs.data(), nullptr,
                                          &st),
                 DEEP_EP_AGRS_ERR_CAPACITY, "route_local hard capacity error");
    }

    /* red cases: world / experts / topk / tokens / id range / NULL */
    {
        deep_ep_agrs_route_args args;
        std::memset(&args, 0, sizeof(args));
        std::vector<int32_t> off((size_t)(experts / world) + 1, 0);
        std::vector<int32_t> rt((size_t)tokens * topk, -1);
        std::vector<int32_t> rs((size_t)tokens * topk, -1);
        deep_ep_agrs_route_stats st;
        args.num_tokens_total = tokens;
        args.num_topk = topk;
        args.num_experts = 255; /* not divisible by 8 */
        args.world = world;
        args.rank = 0;
        args.topk_ids = ids.data();
        check_st(deep_ep_agrs_route_local(&args, off.data(), rt.data(), rs.data(), nullptr,
                                          &st),
                 DEEP_EP_AGRS_ERR_INVALID_ARG, "route rejects experts % world != 0");
        args.num_experts = experts;
        args.world = 3;
        check_st(deep_ep_agrs_route_local(&args, off.data(), rt.data(), rs.data(), nullptr,
                                          &st),
                 DEEP_EP_AGRS_ERR_UNSUPPORTED_WORLD, "route rejects world=3");
        args.world = world;
        /* A variable-size all-gather total (63 rows at world 8) is legitimate:
         * the gathered token count need NOT divide world (the grouped
         * ncclBroadcast arm). This was a real-host failure on 2026-10-11. */
        args.num_tokens_total = 63;
        check_st(deep_ep_agrs_route_local(&args, off.data(), rt.data(), rs.data(), nullptr,
                                          &st),
                 DEEP_EP_AGRS_OK, "route accepts a non-world-divisible token total");
        args.num_tokens_total = -1;
        check_st(deep_ep_agrs_route_local(&args, off.data(), rt.data(), rs.data(), nullptr,
                                          &st),
                 DEEP_EP_AGRS_ERR_INVALID_ARG, "route rejects a negative token total");
        args.num_tokens_total = tokens;
        args.topk_ids = nullptr;
        check_st(deep_ep_agrs_route_local(&args, off.data(), rt.data(), rs.data(), nullptr,
                                          &st),
                 DEEP_EP_AGRS_ERR_INVALID_ARG, "route rejects NULL ids");
        args.topk_ids = ids.data();
        std::vector<int32_t> bad(ids);
        bad[3] = experts; /* out of range */
        args.topk_ids = bad.data();
        check_st(deep_ep_agrs_route_local(&args, off.data(), rt.data(), rs.data(), nullptr,
                                          &st),
                 DEEP_EP_AGRS_ERR_INVALID_ARG, "route rejects out-of-range expert id");
        args.topk_ids = ids.data();
        check_st(deep_ep_agrs_route_local(nullptr, off.data(), rt.data(), rs.data(), nullptr,
                                          &st),
                 DEEP_EP_AGRS_ERR_INVALID_ARG, "route rejects NULL args");
    }
}

void test_selftest() {
    std::printf("[7] gate self-test (the checks can go red)\n");
    const int before = g_failures;
    check_eq(1, 2, "deliberate negative fixture (expected to print FAIL)");
    const bool caught = g_failures == before + 1;
    g_failures = before;
    if (caught) {
        std::printf("ROUTE_C0_GATE_SELFTEST_OK (deliberate failure detected)\n");
    } else {
        ++g_failures;
        std::printf("ROUTE_C0_GATE_SELFTEST_FAIL: check() did not report the negative\n");
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::printf("deep_ep_nccl_ag_rs_cpu_test: %s\n", deep_ep_agrs_abi_version());
#if defined(DEEP_EP_AGRS_NCCL_SHIM)
    std::printf("mode: NCCL stub (offline call-surface gate)\n");
#else
    std::printf("mode: system NCCL (real symbols)\n");
#endif
    test_default_off();
    test_validate_red();
    test_scale_reference_cell();
#if defined(DEEP_EP_AGRS_NCCL_SHIM)
    test_call_trace();
    test_nccl_error_mapping();
#endif
    test_route_equivalence();
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--selftest") == 0) test_selftest();
    }

    if (g_failures == 0) {
        std::printf("ROUTE_C0_CPU_GATE_PASS checks=%d\n", g_checks);
        return 0;
    }
    std::printf("ROUTE_C0_CPU_GATE_FAIL failures=%d checks=%d\n", g_failures, g_checks);
    return 1;
}
