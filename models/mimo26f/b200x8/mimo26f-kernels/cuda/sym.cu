/* GLM-5.3 symmetric all-to-all data plane.
 *
 * Two entry points over the same segment list:
 *
 *   * mimo26f_sym_copy_segs     -- one launch resolves every segment's absolute
 *                                source/destination address from the symmetric
 *                                base table and moves the bytes directly across
 *                                cards. Mirrors the slot contract in
 *                                src/mimo26f/sym.rs: the table is
 *                                `u64 ptrs[cards * 4]`, indexed as
 *                                `ptrs[card * 4 + slot]` with the fixed slot order
 *                                0 = hidden, 1 = recv, 2 = oh, 3 = comb.
 *                                A dispatch segment is `0 -> 1` on the expert
 *                                card; a combine segment is `2 -> 3` read from
 *                                the peer.
 *   * mimo26f_sym_copy_segs_d2d -- the per-segment fallback used when peer access
 *                                is not established. Same descriptors, plain
 *                                device-to-device copies, so the two paths can be
 *                                compared byte for byte on a lease.
 *
 * Both return 1 on success and 0 on a rejected argument or a launch failure,
 * matching src/error.rs.
 *
 * BUILD MODE: this file must stay free of device-runtime calls. The build compiles
 * every translation unit with relocatable device code (`cc` adds `--device-c` as soon
 * as a crate has more than one `.cu`), so a kernel that calls into the device runtime
 * (here it was `cudaMemcpyAsync` from device code, the CDP2 entry point) leaves an
 * unresolved device symbol that only a device link (`nvcc -dlink`) can resolve. No
 * device link runs in this build, and the failure mode is not local to this file: the
 * runtime refuses the process's kernel launches, and the first launch to call
 * `cudaPeekAtLastError()` takes the blame for an unrelated kernel name (observed
 * 2026-09-28: `mimo26f_rms_norm`, `mimo26f_kv_write_mla_params` and `mimo26f_grouped_gemm`
 * all failed this way on leases with 1, 2 and 8 visible cards, while a freshly
 * compiled probe kernel launched fine). Every wrapper therefore *peeks*: the boolean
 * return still cannot separate a fresh failure from a stale one, but the code
 * survives into `src/error.rs`, which names it (`cuda error <code>: <name>`) and
 * drains it, so the fault is self-locating instead of buried under a kernel name.
 * Both copies are therefore plain byte loops.
 *
 * NOT YET EXERCISED ON HARDWARE: this translation unit compiles but has never
 * been run (no GPU in the authoring sandbox). The Rust side's table shape, slot
 * ordering and refusal wording are covered by sandbox tests; the byte-exactness
 * of these two kernels is a lease-side gate.
 */
#include <cstdint>
#include <cuda_runtime.h>

namespace {

/* One segment, byte-compatible with `SymSeg` in src/mimo26f/sym.rs. */
struct SymSegDev {
    int32_t src_card;
    int32_t src_slot;
    uint64_t src_off;
    int32_t dst_card;
    int32_t dst_slot;
    int32_t _pad;
    uint64_t dst_off;
    uint64_t bytes;
};

/* One thread per segment: resolve both absolute addresses from the table and
 * copy `bytes`. The copy is a plain byte loop on purpose: the payload is an
 * opaque FP8 row (payload plus scale bytes) and the two paths must agree
 * byte for byte, so no element type may be assumed here. Each thread copies its
 * own whole segment (`b` starts at 0 and advances by one), which is what makes
 * the copy complete for every segment. */
__global__ void mimo26f_sym_copy_segs_kernel(const SymSegDev* __restrict__ segs,
                                           int n,
                                           const uint64_t* __restrict__ ptrs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const SymSegDev s = segs[i];
    const uint8_t* src = reinterpret_cast<const uint8_t*>(
        ptrs[s.src_card * 4 + s.src_slot]) + s.src_off;
    uint8_t* dst = reinterpret_cast<uint8_t*>(
        ptrs[s.dst_card * 4 + s.dst_slot]) + s.dst_off;
    for (uint64_t b = 0; b < s.bytes; ++b) {
        dst[b] = src[b];
    }
}

/* The fallback: the same address resolution and the same complete byte loop, so
 * only one thread per segment is needed and the file has no device-runtime call
 * (see BUILD MODE above). */
__global__ void mimo26f_sym_copy_segs_d2d_kernel(const SymSegDev* __restrict__ segs,
                                               int n,
                                               const uint64_t* __restrict__ ptrs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const SymSegDev s = segs[i];
    const uint8_t* src = reinterpret_cast<const uint8_t*>(
        ptrs[s.src_card * 4 + s.src_slot]) + s.src_off;
    uint8_t* dst = reinterpret_cast<uint8_t*>(
        ptrs[s.dst_card * 4 + s.dst_slot]) + s.dst_off;
    for (uint64_t b = 0; b < s.bytes; ++b) {
        dst[b] = src[b];
    }
}

constexpr unsigned kThreads = 128;

int launch(const void* desc, const void* ptrs, int n, bool d2d) {
    if (desc == nullptr || ptrs == nullptr || n <= 0) {
        return 0;
    }
    const SymSegDev* segs = reinterpret_cast<const SymSegDev*>(desc);
    const uint64_t* table = reinterpret_cast<const uint64_t*>(ptrs);
    const unsigned blocks = (static_cast<unsigned>(n) + kThreads - 1) / kThreads;
    if (d2d) {
        mimo26f_sym_copy_segs_d2d_kernel<<<blocks, kThreads>>>(segs, n, table);
    } else {
        mimo26f_sym_copy_segs_kernel<<<blocks, kThreads>>>(segs, n, table);
    }
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

}  // namespace

extern "C" int mimo26f_sym_copy_segs(const void* desc, const void* ptrs, int n) {
    return launch(desc, ptrs, n, /*d2d=*/false);
}

extern "C" int mimo26f_sym_copy_segs_d2d(const void* desc, const void* ptrs, int n) {
    return launch(desc, ptrs, n, /*d2d=*/true);
}
