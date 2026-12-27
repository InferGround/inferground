// SPDX-License-Identifier: Apache-2.0
// Hy4f vision tower (P6): the packed-QKV dense context attention through FlashInfer 0.7.4's own
// host code (see vit_fmha.h). Host code only: this file sets FlashInfer's runner parameters,
// supplies the one cubin, and turns FlashInfer's exceptions into return codes; FlashInfer's
// TllmGenFmhaRunner selects the kernel, fills its parameter block and launches it
// (include/flashinfer/trtllm/fmha/fmhaRunner.cuh, fmhaKernels.cuh TllmGenFmhaKernel::run,
// kernelParams.h KernelParams::setKernelParams; paths relative to the flashinfer package).
// The only device code in this translation unit is what FlashInfer's headers define (lse.cuh).
//
// Compiled by the vit native build against the flashinfer-python 0.7.4 wheel and the
// flashinfer-cubin 0.7.4 metainfo header, with FlashInfer's JIT flags and the defines
// TLLM_GEN_FMHA_CUBIN_PATH and TLLM_GEN_FMHA_METAINFO_HASH its fmha module is built with.
#include "vit_fmha_fi.h"

#include <flashinfer/trtllm/fmha/fmhaRunner.cuh>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iterator>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>

namespace {

// ------------------------------------------------------------------------- SHA-256 (FIPS 180-4)

std::string sha256_hex(const void* data, size_t bytes) {
  static const uint32_t k[64] = {
      0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
      0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
      0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
      0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
      0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
      0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
      0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
      0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  auto block = [&](const unsigned char* b) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(b[4 * i]) << 24) | (uint32_t(b[4 * i + 1]) << 16) | (uint32_t(b[4 * i + 2]) << 8) | b[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
      uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
      hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
    }
    h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  };
  const unsigned char* p = static_cast<const unsigned char*>(data);
  size_t full = bytes / 64;
  for (size_t i = 0; i < full; ++i) block(p + 64 * i);
  unsigned char tail[128] = {0};
  size_t rest = bytes - 64 * full;
  std::memcpy(tail, p + 64 * full, rest);
  tail[rest] = 0x80;
  size_t tail_len = rest + 9 <= 64 ? 64 : 128;
  uint64_t bits = uint64_t(bytes) * 8;
  for (int i = 0; i < 8; ++i) tail[tail_len - 1 - i] = static_cast<unsigned char>(bits >> (8 * i));
  for (size_t i = 0; i < tail_len; i += 64) block(tail + i);
  static const char* hex = "0123456789abcdef";
  std::string out;
  for (uint32_t v : h)
    for (int i = 28; i >= 0; i -= 4) out += hex[(v >> i) & 0xf];
  return out;
}

// ------------------------------------------------------------------------- the cubin supply

// The image the open handle supplies; FlashInfer asks for cubins through a free function, so the
// supply is process-wide (one handle at a time, vit_fmha.h).
std::mutex g_supply_lock;
const std::string* g_supply = nullptr;
std::atomic<unsigned> g_refusals{0};
std::string g_last_refused;  // guarded by g_supply_lock

void report(const char* what, const std::string& detail) {
  std::fprintf(stderr, "hy4f_vit_fmha: %s: %s\n", what, detail.c_str());
}

}  // namespace

// FlashInfer's loadKernel asks for every cubin it launches by name and sha256 through this
// function (declared in fmhaKernels.cuh; FlashInfer's own definition, cubin_loader.h, is not
// compiled into this library). Only HY4F_VIT_FMHA_KERNEL's cubin is supplied; any other request is
// refused with an empty image, which FlashInfer turns into an exception ("Failed to load cubin").
namespace flashinfer::trtllm_cubin_loader {
std::string getCubin(const std::string& name, const std::string& sha256) {
  std::lock_guard<std::mutex> lock(g_supply_lock);
  if (!g_supply || name != hy4f_vit_fmha_detail::cubin_request_name() || sha256 != HY4F_VIT_FMHA_CUBIN_SHA256) {
    ++g_refusals;
    g_last_refused = name;
    report("refused a cubin request", name + " sha256 " + sha256);
    return std::string();
  }
  return *g_supply;
}
}  // namespace flashinfer::trtllm_cubin_loader

// FlashInfer's runner calls this after every launch (fmhaKernels.cuh, tryRun); its own definition
// (csrc/fmhaReduction.cu) returns at once unless the kernel's multi-CTA KV mode needs the separate
// reduction kernel, which this attention never uses (multi-CTA KV disabled). This library does not
// build that kernel; a request for it is an error.
namespace tensorrt_llm::kernels {
void runFmhaReduction(TllmGenFmhaKernelMetaInfo const& kernelMeta, KernelParams const&, int32_t, bool, cudaStream_t) {
  if (isGmemReductionWithSeparateKernel(static_cast<MultiCtasKvMode>(kernelMeta.mMultiCtasKvMode))) {
    throw std::runtime_error(std::string("the kernel ") + kernelMeta.mFuncName +
                             " needs FlashInfer's separate reduction kernel, which this library does not build");
  }
}
}  // namespace tensorrt_llm::kernels

struct hy4f_vit_fmha {
  std::string image;
  CUmodule module = nullptr;
  CUfunction function = nullptr;
  int device = -1;
  TllmGenFmhaRunner* runner = nullptr;
};

namespace hy4f_vit_fmha_detail {

std::string cubin_request_name() {
  return tllm_gen_fmha_cubin_path + "/" + HY4F_VIT_FMHA_KERNEL + ".cubin";
}

unsigned cubin_refusals() { return g_refusals.load(); }

std::string last_refused_request() {
  std::lock_guard<std::mutex> lock(g_supply_lock);
  return g_last_refused;
}

const tensorrt_llm::kernels::TllmGenFmhaKernelMetaInfo* meta_row() {
  for (auto const& m : tensorrt_llm::kernels::sTllmGenFmhaKernelMetaInfos) {
    if (m.mFuncName && std::strcmp(m.mFuncName, HY4F_VIT_FMHA_KERNEL) == 0) return &m;
  }
  return nullptr;
}

TllmGenFmhaRunnerParams runner_params(const hy4f_vit_fmha_problem& p, TileScheduler scheduler,
                                      TrtllmGenAttentionMaskType mask) {
  TllmGenFmhaRunnerParams r{};
  const int row = (p.heads_q + 2 * p.heads_kv) * HY4F_VIT_FMHA_HEAD_DIM;
  r.qkvPtr = p.qkv;
  r.qPtr = nullptr;
  r.kPtr = nullptr;
  r.vPtr = nullptr;
  r.kvPageIdxPtr = nullptr;
  r.seqLensKvPtr = p.seq_lens_kv;
  r.oPtr = p.o;
  r.mHeadDimQk = HY4F_VIT_FMHA_HEAD_DIM;
  r.mHeadDimV = HY4F_VIT_FMHA_HEAD_DIM;
  r.mNumHeadsQ = p.heads_q;
  r.mNumHeadsKv = p.heads_kv;
  r.mNumHeadsQPerKv = p.heads_q / p.heads_kv;
  r.mBatchSize = p.batch;
  r.mMaxSeqLenKv = p.max_seq_len;
  r.mQkvLayout = QkvLayout::PackedQkv;
  r.mMultiProcessorCount = p.sm_count;
  r.stream = nullptr;
  // As the ragged launcher sets them: the device scale pointers take precedence and are unused.
  r.outputScale = 1.0;
  r.outputScalePtr = nullptr;
  r.scaleSoftmaxLog2 = p.softmax_scale * flashinfer::math::log2e_d;
  r.scaleSoftmaxLog2Ptr = nullptr;
  r.mScaleSfO = 1.0;
  r.mChunkedAttentionSize = 0;
  r.mLeftSlidingWindow = -1;
  r.mRightSlidingWindow = -1;
  r.mMaxSeqLenQ = p.max_seq_len;
  r.mSumOfSeqLensQ = p.sum_seq_len;
  r.mSumOfSeqLensKv = p.sum_seq_len;
  r.cumSeqLensKvPtr = p.cu_seqlens_kv;
  r.cumSeqLensQPtr = p.cu_seqlens_q;
  r.ptrAttentionSinks = nullptr;
  r.enable_pdl = p.enable_pdl;
  // The packed layout's own strides: tokens one packed row apart, heads one head width apart, and
  // the singleton batch dimension's stride 0, as the ragged launcher passes for its K/V.
  r.kStrideKeysValues = row;
  r.kStrideHeads = HY4F_VIT_FMHA_HEAD_DIM;
  r.kStrideBatch = 0;
  r.vStrideKeysValues = row;
  r.vStrideHeads = HY4F_VIT_FMHA_HEAD_DIM;
  r.vStrideBatch = 0;
  r.mKernelType = FmhaKernelType::Context;
  r.mTileScheduler = scheduler;
  r.mMultiCtasKvMode = false;
  r.mMaskType = mask;
  r.multiCtasKvScratchPtr = p.scratch;
  r.mSkipsSoftmaxWhenPossible = false;
  r.mSkipSoftmaxThresholdScaleFactor = 0.0f;
  r.mUseFp16Softmax = false;
  r.mUsesSpcompress = false;
  r.ptrSageAttnSfsQ = r.ptrSageAttnSfsK = r.ptrSageAttnSfsP = r.ptrSageAttnSfsV = nullptr;
  return r;
}

int launch(hy4f_vit_fmha* f, const TllmGenFmhaRunnerParams& r) {
  const unsigned before = g_refusals.load();
  try {
    auto [found, info] = f->runner->isSupportedWithInfo(r);
    if (!found) {
      report("FlashInfer has no kernel for these parameters", info);
      return HY4F_VIT_FMHA_ECUBIN;
    }
    f->runner->run(r);
  } catch (const std::exception& e) {
    report("FlashInfer's runner failed", e.what());
    return g_refusals.load() != before ? HY4F_VIT_FMHA_ECUBIN : HY4F_VIT_FMHA_EFLASHINFER;
  } catch (...) {
    report("FlashInfer's runner failed", "a non-standard exception");
    return HY4F_VIT_FMHA_EFLASHINFER;
  }
  return g_refusals.load() != before ? HY4F_VIT_FMHA_ECUBIN : 0;
}

}  // namespace hy4f_vit_fmha_detail

// ------------------------------------------------------------------------- the C ABI

extern "C" {

size_t hy4f_vit_fmha_params_bytes(void) { return sizeof(KernelParams); }

void hy4f_vit_fmha_describe(struct hy4f_vit_fmha_info* out) {
  if (!out) return;
  std::memset(out, 0, sizeof(*out));
  out->kernel = HY4F_VIT_FMHA_KERNEL;
  out->cubin_sha256 = HY4F_VIT_FMHA_CUBIN_SHA256;
  out->params_bytes = static_cast<unsigned>(sizeof(KernelParams));
  if (const auto* m = hy4f_vit_fmha_detail::meta_row()) {
    out->shared_bytes = static_cast<unsigned>(m->mSharedMemBytes);
    out->threads = static_cast<unsigned>(m->mThreadsPerCTA);
    out->step_q = static_cast<unsigned>(m->mStepQ);
  }
}

int hy4f_vit_fmha_open(const void* cubin, size_t bytes, int device, hy4f_vit_fmha** out) {
  if (!cubin || bytes < 64 || !out || device < 0) return HY4F_VIT_FMHA_EINVAL;
  *out = nullptr;
  // The image and FlashInfer's metadata row must both be the pinned cubin.
  const auto* m = hy4f_vit_fmha_detail::meta_row();
  if (!m || !m->sha256 || std::strcmp(m->sha256, HY4F_VIT_FMHA_CUBIN_SHA256) != 0) {
    report("FlashInfer's metadata does not name the pinned cubin", HY4F_VIT_FMHA_KERNEL);
    return HY4F_VIT_FMHA_ECUBIN;
  }
  if (sha256_hex(cubin, bytes) != HY4F_VIT_FMHA_CUBIN_SHA256) return HY4F_VIT_FMHA_ECUBIN;
  CUdevice current;
  CUresult r = cuCtxGetDevice(&current);
  if (r != CUDA_SUCCESS) return static_cast<int>(r);
  if (static_cast<int>(current) != device) return HY4F_VIT_FMHA_EDEVICE;
  int major = 0, minor = 0, optin = 0;
  if ((r = cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, current)) ||
      (r = cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, current)) ||
      (r = cuDeviceGetAttribute(&optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, current))) {
    return static_cast<int>(r);
  }
  if (major != 10 || minor != 0) return HY4F_VIT_FMHA_EDEVICE;
  // FlashInfer's loadKernels skips a kernel whose shared memory plus its static reserve exceeds the
  // device's opt-in limit; its selection would then find nothing.
  if (static_cast<unsigned>(m->mSharedMemBytes) + TllmGenFmhaKernel::kStaticSmemReserve > static_cast<unsigned>(optin)) {
    return HY4F_VIT_FMHA_ESMEM;
  }
  std::lock_guard<std::mutex> lock(g_supply_lock);
  if (g_supply) return HY4F_VIT_FMHA_EINVAL;  // one handle per process
  hy4f_vit_fmha* f = new (std::nothrow) hy4f_vit_fmha;
  if (!f) return HY4F_VIT_FMHA_ENOMEM;
  f->device = device;
  try {
    f->image.assign(static_cast<const char*>(cubin), bytes);
  } catch (...) {
    delete f;
    return HY4F_VIT_FMHA_ENOMEM;
  }
  // This module's own load of the image: it fails here, with its CUresult, if it would fail inside
  // FlashInfer's runner (which only prints driver errors), and it serves hy4f_vit_fmha_query.
  r = cuModuleLoadData(&f->module, f->image.data());
  if (r == CUDA_SUCCESS) r = cuModuleGetFunction(&f->function, f->module, HY4F_VIT_FMHA_KERNEL);
  if (r == CUDA_SUCCESS && static_cast<unsigned>(m->mSharedMemBytes) >= TllmGenFmhaKernel::kSmemOptInThreshold) {
    r = cuFuncSetAttribute(f->function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, m->mSharedMemBytes);
  }
  if (r != CUDA_SUCCESS) {
    if (f->module) (void)cuModuleUnload(f->module);
    delete f;
    return static_cast<int>(r);
  }
  try {
    f->runner = new TllmGenFmhaRunner(DATA_TYPE_BF16, DATA_TYPE_BF16, DATA_TYPE_BF16, DATA_TYPE_BF16);
  } catch (const std::exception& e) {
    report("FlashInfer's runner could not be built", e.what());
    (void)cuModuleUnload(f->module);
    delete f;
    return HY4F_VIT_FMHA_EFLASHINFER;
  }
  g_supply = &f->image;
  *out = f;
  return 0;
}

int hy4f_vit_fmha_run(hy4f_vit_fmha* f, const struct hy4f_vit_fmha_problem* p, CUstream stream) {
  if (!f || !p || !p->qkv || !p->o || !p->cu_seqlens_q || !p->cu_seqlens_kv || !p->seq_lens_kv) {
    return HY4F_VIT_FMHA_EINVAL;
  }
  if (p->batch < 1 || p->heads_q < 1 || p->heads_kv < 1 || p->heads_q % p->heads_kv || p->max_seq_len < 1 ||
      p->sum_seq_len < p->max_seq_len || p->sm_count < 1 || (p->enable_pdl != 0 && p->enable_pdl != 1) ||
      !(p->softmax_scale > 0.0) || p->softmax_scale > 1e30) {
    return HY4F_VIT_FMHA_EINVAL;
  }
  if (reinterpret_cast<uintptr_t>(p->qkv) % 16 || reinterpret_cast<uintptr_t>(p->o) % 16) return HY4F_VIT_FMHA_EALIGN;
  TllmGenFmhaRunnerParams r =
      hy4f_vit_fmha_detail::runner_params(*p, TileScheduler::Static, TrtllmGenAttentionMaskType::Dense);
  r.stream = reinterpret_cast<cudaStream_t>(stream);
  return hy4f_vit_fmha_detail::launch(f, r);
}

int hy4f_vit_fmha_query(const hy4f_vit_fmha* f, struct hy4f_vit_fmha_func_attrs* out) {
  if (!f || !out) return HY4F_VIT_FMHA_EINVAL;
  std::memset(out, 0, sizeof(*out));
  CUresult r;
  if ((r = cuFuncGetAttribute(&out->num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, f->function)) ||
      (r = cuFuncGetAttribute(&out->max_threads_per_block, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, f->function)) ||
      (r = cuFuncGetAttribute(&out->static_shared_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f->function)) ||
      (r = cuFuncGetAttribute(&out->max_dynamic_shared_bytes, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                              f->function)) ||
      (r = cuFuncGetAttribute(&out->ptx_version, CU_FUNC_ATTRIBUTE_PTX_VERSION, f->function)) ||
      (r = cuFuncGetAttribute(&out->binary_version, CU_FUNC_ATTRIBUTE_BINARY_VERSION, f->function))) {
    return static_cast<int>(r);
  }
  out->param_bytes = static_cast<int>(sizeof(KernelParams));
  return 0;
}

void hy4f_vit_fmha_close(hy4f_vit_fmha* f) {
  if (!f) return;
  {
    std::lock_guard<std::mutex> lock(g_supply_lock);
    if (g_supply == &f->image) g_supply = nullptr;
  }
  delete f->runner;
  (void)cuModuleUnload(f->module);
  delete f;
}

}  // extern "C"
