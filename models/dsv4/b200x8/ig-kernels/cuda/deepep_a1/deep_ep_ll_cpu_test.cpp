// deep_ep_ll_cpu_test.cpp -- GPU-free gate for the A2.11 LL C ABI surface.
//
// It exercises only host-side validation and pure math: the RDMA size hint, the
// argument checks that run BEFORE any CUDA/NVSHMEM call, the guard-info
// defaults and the error strings. It never initialises NVSHMEM and never
// launches a kernel, so it is safe on the CPU-only build host.
//
// English-only code.
#include "deep_ep_cabi.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

void check_eq(long long got, long long want, const char* what) {
    if (got != want) {
        ++g_failures;
        std::printf("FAIL: %s (got %lld want %lld)\n", what, got, want);
    }
}

}  // namespace

int main() {
    int64_t hint2 = 0;
    deep_ep_status st = deep_ep_ll_rdma_size_hint(2, 7168, 2, 256, &hint2);
    check_eq(st, DEEP_EP_OK, "size hint rc");
    check(hint2 > 0, "size hint positive");
    check(hint2 % 128 == 0, "size hint 128-aligned");

    int64_t hint4 = 0;
    st = deep_ep_ll_rdma_size_hint(4, 7168, 2, 256, &hint4);
    check_eq(st, DEEP_EP_OK, "size hint rc (num_max=4)");
    check(hint4 > hint2, "size hint grows with num_max");

    int64_t tmp = 0;
    check_eq(deep_ep_ll_rdma_size_hint(0, 7168, 2, 256, &tmp), DEEP_EP_ERR_INVALID_ARG,
             "size hint rejects num_max=0");
    check_eq(deep_ep_ll_rdma_size_hint(2, 1000, 2, 256, &tmp), DEEP_EP_ERR_UNSUPPORTED_HIDDEN,
             "size hint rejects unsupported hidden");
    check_eq(deep_ep_ll_rdma_size_hint(2, 7168, 0, 256, &tmp), DEEP_EP_ERR_INVALID_ARG,
             "size hint rejects num_ranks=0");
    check_eq(deep_ep_ll_rdma_size_hint(2, 7168, 2, 256, nullptr), DEEP_EP_ERR_INVALID_ARG,
             "size hint rejects NULL out");

    deep_ep_ll_buffer* buf = reinterpret_cast<deep_ep_ll_buffer*>(0x1);
    check_eq(deep_ep_ll_buffer_create(nullptr, "/tmp", &buf), DEEP_EP_ERR_INVALID_ARG,
             "create rejects NULL args");
    check(buf == nullptr, "create clears out on NULL args");

    deep_ep_ll_init_args args{};
    args.rank = 0;
    args.num_ranks = 2;
    args.device_id = 0;
    args.num_experts = 256;
    args.hidden = 7168;
    args.num_max_dispatch_tokens_per_rank = 2;
    args.num_qps_per_rank = 128;
    args.allow_nvlink_for_low_latency_mode = 1;

    deep_ep_ll_init_args bad = args;
    bad.num_ranks = 3;  /* 3*2 % 4 != 0 */
    check_eq(deep_ep_ll_buffer_create(&bad, "/tmp", &buf), DEEP_EP_ERR_INVALID_ARG,
             "create rejects non-TMA-multiple world*num_max");
    bad = args;
    bad.num_qps_per_rank = 64;
    check_eq(deep_ep_ll_buffer_create(&bad, "/tmp", &buf), DEEP_EP_ERR_INVALID_ARG,
             "create rejects wrong num_qps_per_rank");
    bad = args;
    bad.hidden = 1234;
    check_eq(deep_ep_ll_buffer_create(&bad, "/tmp", &buf), DEEP_EP_ERR_UNSUPPORTED_HIDDEN,
             "create rejects unsupported hidden");
    check_eq(deep_ep_ll_buffer_create(&args, "", &buf), DEEP_EP_ERR_INVALID_ARG,
             "create rejects empty rendezvous dir (no CUDA touched)");

    check_eq(deep_ep_ll_buffer_destroy(nullptr), DEEP_EP_ERR_INVALID_ARG, "destroy rejects NULL");
    deep_ep_ll_handle_destroy(nullptr);
    check_eq(deep_ep_ll_handle_get_shapes(nullptr, nullptr, nullptr, nullptr, nullptr),
             DEEP_EP_ERR_INVALID_ARG, "get_shapes rejects NULL handle");
    check_eq(deep_ep_ll_ibgda_diag(nullptr, nullptr), DEEP_EP_ERR_NOT_READY,
             "ibgda diag rejects NULL buffer");

    int32_t o = -7, t = -7, b = -7, g = -7, s = -7, rc = -7;
    check_eq(deep_ep_ll_combine_guard_info(&o, &t, &b, &g, &s, &rc), DEEP_EP_OK,
             "guard info rc");
    check(o == -1 && t == -1 && b == -1 && g == -1 && s == -1 && rc == -1,
          "guard info defaults before any combine");

    const char* ver = deep_ep_ll_version();
    check(ver != nullptr && std::strstr(ver, "v1.2.1") != nullptr, "version names upstream pin");
    check(deep_ep_ll_last_error() != nullptr, "last_error non-null");

    if (g_failures == 0) {
        std::printf("LL_CPU_TEST_PASS hint_num_max2=%lld hint_num_max4=%lld\n",
                    static_cast<long long>(hint2), static_cast<long long>(hint4));
    } else {
        std::printf("LL_CPU_TEST_FAIL failures=%d\n", g_failures);
    }
    return g_failures == 0 ? 0 : 1;
}
