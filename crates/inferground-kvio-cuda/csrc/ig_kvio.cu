// C ABI over SGLang's HiCache transfer kernels (csrc/vendor/sglang/kvcacheio).
//
// The kernels and their launch helpers are SGLang's, unchanged. This file only
// replaces the tvm-ffi tensor front ends (`run_one`, `run_all`, `*_mla`):
// it builds the same parameter structs those front ends build from tensor
// views, applies the same checks as plain conditions, and launches on the
// caller's stream. Kernel choice mirrors `use_hicache_tma_kernel` and
// `_jit_hicache_module` in sglang/kernels/ops/kvcache/hicache.py (v0.5.22).

#include "ig_kvio.h"

#include <kvcacheio/hicache.cuh>
#include <kvcacheio/hicache_tma.cuh>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstring>
#include <exception>
#include <string>

// sgl-kernel's warp-per-item transfer kernels (device half of
// kvcacheio/transfer.cu, vendored verbatim; the torch launchers are not).
#define WARP_SIZE 32
#include <kvcacheio/transfer_device.inc>

namespace {

// Upstream defaults: TMA_STAGE_BYTES, TMA_NUM_STAGES, TMA_STORE_WARPS,
// TMA_BLOCK_QUOTA; register kernel DEFAULT_BLOCK_QUOTA and 1024 threads.
// Devices with smaller opt-in shared memory (such as sm_120 at 99 KiB, where
// the 6 x 32 KiB ring does not fit) fall back to a 3 x 24 KiB ring (~75 KiB)
// so non-128B-multiple MLA rows (576 B, 656 B) still run on the TMA engine.
using Tma = sglang::HiCacheTmaKernel<32 * 1024, 6, 4, 4>;
using TmaCompact = sglang::HiCacheTmaKernel<24 * 1024, 3, 4, 4>;

enum class TmaTier { None, Full, Compact };
constexpr uint32_t kRegisterBlockQuota = 2;
constexpr uint32_t kRegisterThreads = 1024;

thread_local cudaStream_t t_stream = nullptr;
thread_local std::string t_error;

int fail(int code, const std::string& what) {
  t_error = what;
  return code;
}

// Upstream launch helpers resolve the stream through tvm-ffi's environment;
// the entry points below set it for the duration of one launch.
struct StreamScope {
  explicit StreamScope(void* s) { t_stream = static_cast<cudaStream_t>(s); }
  ~StreamScope() { t_stream = nullptr; }
};

bool valid_index_bits(int32_t bits) { return bits == 32 || bits == 64; }

int current_device(int* dev) {
  const cudaError_t e = cudaGetDevice(dev);
  return e == cudaSuccess ? DS_KVIO_OK : fail(DS_KVIO_ECUDA, cudaGetErrorString(e));
}

// _default_unroll in hicache.py.
constexpr uint32_t default_unroll(int64_t element_size) {
  return element_size <= 512 ? 4 : (element_size <= 1024 ? 2 : 1);
}

// The register kernel for one instantiated element size.
template <int64_t kElementSize>
struct Register {
  static constexpr uint32_t kUnroll = default_unroll(kElementSize);
  using K = sglang::HiCacheKernel<kElementSize, kUnroll, kRegisterBlockQuota, kRegisterThreads>;

  static uint32_t num_blocks(uint32_t length) {
    constexpr auto kWorkersPerBlock = kRegisterThreads / sglang::device::copy_lanes_per_worker<kUnroll>();
    return std::min(sglang::host::div_ceil(length, kWorkersPerBlock), kRegisterBlockQuota);
  }

  // HiCacheKernel::run_one / run_one_mla after their tensor checks.
  static void one(const ig_kvio_one_layer_t& p, cudaStream_t stream) {
    const bool mla = p.v_src == nullptr;
    const sglang::HicacheKernelParams params{
        .k_cache_dst = p.k_dst,
        .v_cache_dst = mla ? nullptr : p.v_dst,
        .indices_dst = p.indices_dst,
        .k_cache_src = const_cast<void*>(p.k_src),
        .v_cache_src = mla ? nullptr : const_cast<void*>(p.v_src),
        .indices_src = p.indices_src,
        .kv_cache_src_stride = p.src_stride_bytes,
        .kv_cache_dst_stride = p.dst_stride_bytes,
        .length = p.length,
    };
    const bool i32 = p.index_bits == 32;
    const auto kernel = mla ? (i32 ? K::template kernel_one_mla<int32_t> : K::template kernel_one_mla<int64_t>)
                            : (i32 ? K::template kernel_one<int32_t> : K::template kernel_one<int64_t>);
    sglang::host::LaunchKernel(num_blocks(p.length), kRegisterThreads, stream)(kernel, params);
  }

  // HiCacheKernel::run_all / run_all_mla after their tensor checks.
  static void all(const ig_kvio_all_layer_t& p, cudaStream_t stream) {
    const bool mla = p.v_ptrs_src == nullptr;
    const sglang::HicacheKernelParams params{
        .k_cache_dst = const_cast<void*>(p.k_ptrs_dst),
        .v_cache_dst = mla ? nullptr : const_cast<void*>(p.v_ptrs_dst),
        .indices_dst = p.indices_dst,
        .k_cache_src = const_cast<void*>(p.k_ptrs_src),
        .v_cache_src = mla ? nullptr : const_cast<void*>(p.v_ptrs_src),
        .indices_src = p.indices_src,
        .kv_cache_src_stride = p.src_stride_bytes,
        .kv_cache_dst_stride = p.dst_stride_bytes,
        .length = p.length,
        .num_layers = p.num_layers,
    };
    const bool i32 = p.index_bits == 32;
    const auto kernel = mla ? (i32 ? K::template kernel_all_mla<int32_t> : K::template kernel_all_mla<int64_t>)
                            : (i32 ? K::template kernel_all<int32_t> : K::template kernel_all<int64_t>);
    sglang::host::LaunchKernel(num_blocks(p.length), kRegisterThreads, stream)(kernel, params);
  }
};

// Row sizes from shapes.toml, generated by build.rs as DS_KVIO_REGISTER(bytes).
constexpr int64_t kRegisterSizes[] = {
#define DS_KVIO_REGISTER(bytes) bytes,
#include "register_instances.inc"
#undef DS_KVIO_REGISTER
    0};
constexpr int kNumRegisterSizes = sizeof(kRegisterSizes) / sizeof(kRegisterSizes[0]) - 1;

bool register_has(int64_t row_bytes) {
  for (int i = 0; i < kNumRegisterSizes; ++i) {
    if (kRegisterSizes[i] == row_bytes) return true;
  }
  return false;
}

template <typename F>
bool register_dispatch(int64_t row_bytes, F&& f) {
#define DS_KVIO_REGISTER(bytes)  \
  if (row_bytes == (bytes)) {    \
    f(Register<(bytes)>{});      \
    return true;                 \
  }
#include "register_instances.inc"
#undef DS_KVIO_REGISTER
  (void)f;
  return false;
}

// use_hicache_tma_kernel in hicache.py, with a compact-ring fallback when the
// 6 x 32 KiB ring exceeds the device's opt-in shared memory limit.
int tma_tier(int64_t row_bytes, uint32_t page_size, int device, TmaTier* out) {
  *out = TmaTier::None;
  if (row_bytes <= 0 || row_bytes % 16 != 0) return DS_KVIO_OK;
  int major = 0;
  const cudaError_t e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  if (e != cudaSuccess) return fail(DS_KVIO_ECUDA, cudaGetErrorString(e));
  if (major < 9) return DS_KVIO_OK;
  const auto rb = static_cast<uint32_t>(row_bytes);
  // HiCacheTmaKernel::launch rejects rows wider than one smem stage; upstream's
  // selector never sees such rows (whole-page pools use the item kernels).
  if (row_bytes <= 32 * 1024 && Tma::fits_device(device)) {
    if (page_size == 0 || page_size % Tma::rows_per_chunk(rb) == 0) *out = TmaTier::Full;
    return DS_KVIO_OK;
  }
  if (row_bytes <= 24 * 1024 && TmaCompact::fits_device(device)) {
    if (page_size == 0 || page_size % TmaCompact::rows_per_chunk(rb) == 0) *out = TmaTier::Compact;
    return DS_KVIO_OK;
  }
  return DS_KVIO_OK;
}

int choose(int64_t row_bytes, uint32_t page_size, int device, TmaTier* tier_out = nullptr) {
  TmaTier tier = TmaTier::None;
  if (const int rc = tma_tier(row_bytes, page_size, device, &tier); rc != DS_KVIO_OK) return rc;
  if (tier_out != nullptr) *tier_out = tier;
  if (tier != TmaTier::None) return DS_KVIO_KERNEL_TMA;
  return register_has(row_bytes) ? DS_KVIO_KERNEL_REGISTER : DS_KVIO_KERNEL_NONE;
}

template <typename F>
int guarded(F&& f) {
  try {
    return f();
  } catch (const std::exception& e) {
    return fail(DS_KVIO_ECUDA, e.what());
  } catch (...) {
    return fail(DS_KVIO_ECUDA, "unknown failure in a transfer launch");
  }
}

// sgl-kernel transfer_kv_launcher defaults on CUDA (kvcacheio.py:
// block_quota 2, num_warps_per_block 32).
constexpr int64_t kItemsBlockQuota = 2;
constexpr int64_t kItemsWarpsPerBlock = 32;

template <auto Src, auto Dst>
void launch_items(const ig_kvio_items_t& p, bool mla, cudaStream_t stream) {
  // transfer_kv_launcher's grid: spread items over block_quota blocks of warps.
  auto div_up = [](int64_t x, int64_t y) { return (x + y - 1) / y; };
  const int64_t items_per_warp = div_up(p.num_items, kItemsBlockQuota * kItemsWarpsPerBlock);
  const int32_t num_blocks = static_cast<int32_t>(div_up(p.num_items, items_per_warp * kItemsWarpsPerBlock));
  const int32_t threads = static_cast<int32_t>(kItemsWarpsPerBlock * WARP_SIZE);
  const bool src_tbl = p.src_addr == DS_KVIO_ADDR_TABLE;
  const bool dst_tbl = p.dst_addr == DS_KVIO_ADDR_TABLE;
  const void* src_k = src_tbl ? nullptr : p.src_k;
  void* dst_k = dst_tbl ? nullptr : p.dst_k;
  const void* src_v = (mla || src_tbl) ? nullptr : p.src_v;
  void* dst_v = (mla || dst_tbl) ? nullptr : p.dst_v;
  auto tbl = [](bool is_tbl, const void* x) { return is_tbl ? static_cast<const uintptr_t*>(x) : nullptr; };
  const uintptr_t* src_k_tbl = tbl(src_tbl, p.src_k);
  const uintptr_t* dst_k_tbl = tbl(dst_tbl, p.dst_k);
  const uintptr_t* src_v_tbl = mla ? nullptr : tbl(src_tbl, p.src_v);
  const uintptr_t* dst_v_tbl = mla ? nullptr : tbl(dst_tbl, p.dst_v);
  if (mla) {
    transfer_kernel_impl<Src, Dst, true><<<num_blocks, threads, 0, stream>>>(
        src_k, dst_k, src_v, dst_v, p.src_indices, p.dst_indices, p.start_layer, p.num_layers, p.num_items,
        items_per_warp, p.item_bytes, p.src_layout_dim, p.dst_layout_dim, src_k_tbl, dst_k_tbl, src_v_tbl, dst_v_tbl);
  } else {
    transfer_kernel_impl<Src, Dst, false><<<num_blocks, threads, 0, stream>>>(
        src_k, dst_k, src_v, dst_v, p.src_indices, p.dst_indices, p.start_layer, p.num_layers, p.num_items,
        items_per_warp, p.item_bytes, p.src_layout_dim, p.dst_layout_dim, src_k_tbl, dst_k_tbl, src_v_tbl, dst_v_tbl);
  }
}

template <auto Src>
bool dispatch_items_dst(const ig_kvio_items_t& p, bool mla, cudaStream_t s) {
  switch (p.dst_addr) {
    case DS_KVIO_ADDR_LAYER_FIRST:
      launch_items<Src, get_global_offset_lf<char>>(p, mla, s);
      return true;
    case DS_KVIO_ADDR_PAGE_FIRST:
      launch_items<Src, get_global_offset_pf<char>>(p, mla, s);
      return true;
    case DS_KVIO_ADDR_TABLE:
      launch_items<Src, get_global_offset_lf_tbl<char>>(p, mla, s);
      return true;
    default:
      return false;
  }
}

bool dispatch_items(const ig_kvio_items_t& p, bool mla, cudaStream_t s) {
  switch (p.src_addr) {
    case DS_KVIO_ADDR_LAYER_FIRST:
      return dispatch_items_dst<get_global_offset_lf<const char>>(p, mla, s);
    case DS_KVIO_ADDR_PAGE_FIRST:
      return dispatch_items_dst<get_global_offset_pf<const char>>(p, mla, s);
    case DS_KVIO_ADDR_TABLE:
      return dispatch_items_dst<get_global_offset_lf_tbl<const char>>(p, mla, s);
    default:
      return false;
  }
}

}  // namespace

extern "C" int ig_kvio_transfer_items(const ig_kvio_items_t* p, void* stream) {
  return guarded([&]() -> int {
    if (p == nullptr || p->src_k == nullptr || p->dst_k == nullptr || p->src_indices == nullptr ||
        p->dst_indices == nullptr)
      return fail(DS_KVIO_EINVAL, "items: null buffer or index array");
    if ((p->src_v == nullptr) != (p->dst_v == nullptr)) return fail(DS_KVIO_EINVAL, "items: V given on one side only");
    // transfer_kv_launcher: the item size must be a multiple of 8.
    if (p->item_bytes <= 0 || p->item_bytes % 8 != 0)
      return fail(DS_KVIO_EINVAL, "items: item bytes must be a positive multiple of 8");
    if (p->num_items < 0 || p->num_layers < 0 || p->start_layer < 0)
      return fail(DS_KVIO_EINVAL, "items: negative count");
    if (p->num_items == 0 || p->num_layers == 0) return DS_KVIO_OK;
    const bool mla = p->src_v == nullptr;
    if (!dispatch_items(*p, mla, static_cast<cudaStream_t>(stream)))
      return fail(DS_KVIO_EINVAL, "items: unknown address mode");
    const cudaError_t e = cudaGetLastError();
    return e == cudaSuccess ? DS_KVIO_OK : fail(DS_KVIO_ECUDA, cudaGetErrorString(e));
  });
}

// tvm-ffi's environment stream, consulted by upstream's LaunchKernel(…, DLDevice).
extern "C" TVMFFIStreamHandle TVMFFIEnvGetStream(int32_t /*device_type*/, int32_t /*device_id*/) {
  return t_stream;
}

extern "C" int ig_kvio_kernel_for(int64_t row_bytes, uint32_t page_size, int device) {
  return guarded([&] { return choose(row_bytes, page_size, device); });
}

extern "C" int ig_kvio_transfer_one_layer(const ig_kvio_one_layer_t* p, void* stream) {
  return guarded([&]() -> int {
    if (p == nullptr || p->k_dst == nullptr || p->k_src == nullptr || !valid_index_bits(p->index_bits))
      return fail(DS_KVIO_EINVAL, "one_layer: null buffer or index width not 32/64");
    if ((p->v_dst == nullptr) != (p->v_src == nullptr))
      return fail(DS_KVIO_EINVAL, "one_layer: V given on one side only");
    if (p->row_bytes <= 0 || p->src_stride_bytes < p->row_bytes || p->dst_stride_bytes < p->row_bytes)
      return fail(DS_KVIO_EINVAL, "one_layer: row bytes must fit both strides");
    if (p->length == 0) return DS_KVIO_OK;
    int device = 0;
    if (const int rc = current_device(&device); rc != DS_KVIO_OK) return rc;
    TmaTier tier = TmaTier::None;
    const int kernel = choose(p->row_bytes, p->page_size, device, &tier);
    if (kernel < 0) return kernel;
    StreamScope scope(stream);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (kernel == DS_KVIO_KERNEL_TMA) {
      // HiCacheTmaKernel::run_one_impl after its tensor checks.
      auto run_tma = [&]<typename K>() {
        const bool has_v = p->v_src != nullptr;
        const auto row_bytes = static_cast<uint32_t>(p->row_bytes);
        sglang::HicacheTmaParams params{
            .k_src = p->k_src,
            .v_src = has_v ? p->v_src : nullptr,
            .k_dst = p->k_dst,
            .v_dst = has_v ? p->v_dst : nullptr,
            .indices_src = p->indices_src,
            .indices_dst = p->indices_dst,
            .src_stride = p->src_stride_bytes,
            .dst_stride = p->dst_stride_bytes,
            .row_bytes = row_bytes,
            .length = p->length,
            .num_layers = 1,
            .units_per_row_magic = K::units_per_row_magic(row_bytes),
            .src_is_table = false,
            .dst_is_table = false,
            .has_v = has_v,
            .has_src_map = false,
            .src_map = {},
        };
        if (p->src_rows > 0 && p->src_stride_bytes != p->row_bytes &&
            row_bytes <= sglang::kHicacheTmaMaxMapRowBytes) {
          params.has_src_map = true;
          K::encode_src_map(&params.src_map[0], params.k_src, p->src_rows, row_bytes, p->src_stride_bytes);
          if (has_v) K::encode_src_map(&params.src_map[1], params.v_src, p->src_rows, row_bytes, p->src_stride_bytes);
        }
        K::launch(params, p->index_bits == 32, DLDevice{kDLCUDA, device});
      };
      if (tier == TmaTier::Compact) run_tma.template operator()<TmaCompact>();
      else run_tma.template operator()<Tma>();
      return DS_KVIO_OK;
    }
    if (kernel == DS_KVIO_KERNEL_REGISTER) {
      register_dispatch(p->row_bytes, [&](auto r) { decltype(r)::one(*p, cuda_stream); });
      return DS_KVIO_OK;
    }
    return fail(
        DS_KVIO_EUNSUPPORTED,
        "one_layer: no kernel for " + std::to_string(p->row_bytes) +
            "-byte rows (TMA needs a multiple of 16 on sm90+; add the size to shapes.toml for the register kernel)");
  });
}

extern "C" int ig_kvio_transfer_all_layer(const ig_kvio_all_layer_t* p, void* stream) {
  return guarded([&]() -> int {
    if (p == nullptr || p->k_ptrs_dst == nullptr || p->k_ptrs_src == nullptr || !valid_index_bits(p->index_bits))
      return fail(DS_KVIO_EINVAL, "all_layer: null table or index width not 32/64");
    if ((p->v_ptrs_dst == nullptr) != (p->v_ptrs_src == nullptr))
      return fail(DS_KVIO_EINVAL, "all_layer: V given on one side only");
    if (p->row_bytes <= 0 || p->src_stride_bytes < p->row_bytes || p->dst_stride_bytes < p->row_bytes)
      return fail(DS_KVIO_EINVAL, "all_layer: row bytes must fit both strides");
    if (p->length == 0 || p->num_layers == 0) return DS_KVIO_OK;
    int device = 0;
    if (const int rc = current_device(&device); rc != DS_KVIO_OK) return rc;
    TmaTier tier = TmaTier::None;
    const int kernel = choose(p->row_bytes, p->page_size, device, &tier);
    if (kernel < 0) return kernel;
    StreamScope scope(stream);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (kernel == DS_KVIO_KERNEL_TMA) {
      // HiCacheTmaKernel::run_all_impl after its tensor checks.
      auto run_tma_all = [&]<typename K>() {
        const bool has_v = p->v_ptrs_src != nullptr;
        const auto row_bytes = static_cast<uint32_t>(p->row_bytes);
        const sglang::HicacheTmaParams params{
            .k_src = p->k_ptrs_src,
            .v_src = has_v ? p->v_ptrs_src : nullptr,
            .k_dst = const_cast<void*>(p->k_ptrs_dst),
            .v_dst = has_v ? const_cast<void*>(p->v_ptrs_dst) : nullptr,
            .indices_src = p->indices_src,
            .indices_dst = p->indices_dst,
            .src_stride = p->src_stride_bytes,
            .dst_stride = p->dst_stride_bytes,
            .row_bytes = row_bytes,
            .length = p->length,
            .num_layers = p->num_layers,
            .units_per_row_magic = K::units_per_row_magic(row_bytes),
            .src_is_table = true,
            .dst_is_table = true,
            .has_v = has_v,
            .has_src_map = false,
            .src_map = {},
        };
        K::launch(params, p->index_bits == 32, DLDevice{kDLCUDA, device});
      };
      if (tier == TmaTier::Compact) run_tma_all.template operator()<TmaCompact>();
      else run_tma_all.template operator()<Tma>();
      return DS_KVIO_OK;
    }
    if (kernel == DS_KVIO_KERNEL_REGISTER) {
      register_dispatch(p->row_bytes, [&](auto r) { decltype(r)::all(*p, cuda_stream); });
      return DS_KVIO_OK;
    }
    return fail(DS_KVIO_EUNSUPPORTED, "all_layer: no kernel for " + std::to_string(p->row_bytes) + "-byte rows");
  });
}

extern "C" int ig_kvio_register_row_bytes(int64_t* out, int capacity) {
  const int n = kNumRegisterSizes < capacity ? kNumRegisterSizes : capacity;
  for (int i = 0; i < n; ++i) out[i] = kRegisterSizes[i];
  return kNumRegisterSizes;
}

extern "C" const char* ig_kvio_last_error(void) {
  return t_error.c_str();
}
