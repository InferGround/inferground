// deep_ep_ll_kernels.cu -- DeepEP v1.2.1 low-latency device helpers for the
// InferGround LL C ABI (A2.11).
//
// The upstream csrc/kernels/internode_ll.cu is included VERBATIM (zero upstream
// changes); this TU only adds two small C entry points that need the concrete
// template instantiations:
//   deep_ep_ll_guard_combine(): replicates the upstream combine smem formula,
//       calls cudaFuncSetAttribute(MaxDynamicSharedMemorySize) on the exact
//       combine<false, H, 11, 4> instantiation and reports the cooperative
//       occupancy so the C ABI can assert blocks_per_sm * SM >= grid BEFORE the
//       launch.
//   deep_ep_ll_ibgda_diag_launch(): one-thread diagnostic reading the NVSHMEM
//       IBGDA device state (num_rc_per_pe, npes, P2P heap mapping); this is the
//       internode_ll.cu:181 precondition made observable.
//
// English-only code.

#include <cstdio>
#include <algorithm>

#include <cuda_runtime.h>

#include "internode_ll.cu"

namespace {

int ll_ceil_div_int(int a, int b) {
    return (a + b - 1) / b;
}

// Upstream internode_ll.cu combine() smem formula (v1.2.1 :949-963) evaluated
// for one hidden instantiation.
template <int kHidden>
int ll_guard_combine_impl(int num_experts, int num_device_sms, int num_combined_tokens, int* out) {
    constexpr int kNumMaxTopk = 11;
    constexpr int kNumMaxUnrolls = 4;
    constexpr int kNumStages = 3;
    constexpr int kMaxNumGroups = 2;

    const int num_warp_groups = ll_ceil_div_int(num_experts, num_device_sms);
    const int num_warps_per_group = 32 / num_warp_groups;
    if (num_warp_groups <= 0 || num_warps_per_group <= 0) return -1;
    const int num_warps = num_warp_groups * num_warps_per_group;
    const int num_recv_per_sm = ll_ceil_div_int(num_combined_tokens, num_device_sms);

    const int num_meta_bytes = kHidden / 128 * 4;
    const int num_send_tma_bytes = 32 * static_cast<int>(sizeof(int4)) * kNumMaxUnrolls + 16;
    const int smem_send_size = num_warps * (kNumStages * num_send_tma_bytes + num_meta_bytes);
    const int num_recv_tma_bytes = 16 + kHidden * 2;
    const int smem_recv_size =
        kMaxNumGroups * (kNumStages * num_recv_tma_bytes + kHidden * 2 + kNumStages * num_meta_bytes * 3);
    const int smem_size = std::max(smem_send_size, smem_recv_size);

    auto combine_func = deep_ep::internode_ll::combine<false, kHidden, kNumMaxTopk, kNumMaxUnrolls>;

    cudaError_t e = cudaFuncSetAttribute(
        combine_func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    out[0] = smem_size;
    out[1] = num_warps * 32;
    if (e != cudaSuccess) {
        out[2] = -1;
        out[3] = -1;
        return static_cast<int>(e);
    }

    int blocks = -1;
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, combine_func, num_warps * 32, static_cast<size_t>(smem_size));
    out[2] = (e == cudaSuccess) ? blocks : -1;

    // Upstream combine grid (internode_ll.cu:932-939).
    const int grid = std::max(ll_ceil_div_int(num_experts, num_warp_groups),
                              num_recv_per_sm == 0 ? 1
                                                   : ll_ceil_div_int(num_combined_tokens, num_recv_per_sm));
    out[3] = grid;
    return (e == cudaSuccess) ? 0 : static_cast<int>(e);
}

__global__ void ll_ibgda_diag_kernel(int* out) {
    out[0] = static_cast<int>(deep_ep::ibgda_get_state()->num_rc_per_pe);
    out[1] = static_cast<int>(nvshmemi_device_state_d.npes);
    out[2] = (nvshmemi_device_state_d.peer_heap_base_p2p[0] != nullptr) ? 1 : 0;
    out[3] = (nvshmemi_device_state_d.peer_heap_base_p2p[1] != nullptr) ? 1 : 0;
}

}  // namespace

extern "C" int deep_ep_ll_guard_combine(int hidden, int num_experts, int num_device_sms,
                                        int num_combined_tokens, int* out) {
    out[0] = out[1] = out[2] = out[3] = -1;
    switch (hidden) {
        case 2048: return ll_guard_combine_impl<2048>(num_experts, num_device_sms, num_combined_tokens, out);
        case 2560: return ll_guard_combine_impl<2560>(num_experts, num_device_sms, num_combined_tokens, out);
        case 4096: return ll_guard_combine_impl<4096>(num_experts, num_device_sms, num_combined_tokens, out);
        case 5120: return ll_guard_combine_impl<5120>(num_experts, num_device_sms, num_combined_tokens, out);
        case 6144: return ll_guard_combine_impl<6144>(num_experts, num_device_sms, num_combined_tokens, out);
        case 7168: return ll_guard_combine_impl<7168>(num_experts, num_device_sms, num_combined_tokens, out);
        case 8192: return ll_guard_combine_impl<8192>(num_experts, num_device_sms, num_combined_tokens, out);
        default: return -1;
    }
}

extern "C" int deep_ep_ll_ibgda_diag_launch(int* d_out) {
    ll_ibgda_diag_kernel<<<1, 1>>>(d_out);
    cudaError_t e = cudaDeviceSynchronize();
    return static_cast<int>(e);
}
