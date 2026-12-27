// SPDX-License-Identifier: Apache-2.0
//
// CPU check of vit_fmha_fi.cu at build time (no GPU, no CUDA library): the library's C ABI runs
// FlashInfer 0.7.4's own runner (include/flashinfer/trtllm/fmha/fmhaRunner.cuh, from the wheel the
// build compiles against) over stand-ins for every CUDA driver and runtime entry it references.
// The binary is linked with -cudart none and without -lcuda, so no CUDA library is loaded or can
// be. The stand-ins record each cuModuleLoadData image, cuModuleGetFunction name,
// cuFuncSetAttribute call, every cuTensorMapEncodeTiled argument, and cuLaunchKernelEx's
// configuration, attributes and parameter block. Checked for every shape:
//   - exactly one launch, of HY4F_VIT_FMHA_KERNEL, from the pinned cubin image (byte for byte);
//   - block = the kernel's threads, dynamic shared memory = the kernel's (FlashInfer's metadata
//     row), the shared memory opt-in set on that function, cluster (1, 1, 1), PDL as asked;
//   - the grid: (ceil(max_seq_len / the kernel's Q step), heads_q, batch);
//   - every tensor map against the packed-QKV layout of vit_fmha.h: BF16, the base addresses of
//     Q, K, V (inside the packed rows) and O, the head dimension innermost, and each outer
//     dimension's extent and byte stride (tokens one packed row apart, heads 256 bytes apart);
//   - the parameter block's scalars as FlashInfer's own KernelParams type names them: the
//     softmax scale times log2(e), the output scale, heads, batch, sequence lengths, pointers.
// Negative controls: the Persistent scheduler and the causal mask make FlashInfer ask for other
// cubins, which the library's supply refuses (no launch, HY4F_VIT_FMHA_ECUBIN); a wrong softmax
// scale and a wrong K stride are caught by the checks above; a wrong cubin image, a misaligned
// tensor and a bad head ratio are refused.
//
// Prints "HY4F_VIT_FMHA_CHECK PASS ..." on success; exit status 1 on any failure. With --layout it
// also prints, for vit_fmha_cubin_check.py, a LAYOUT line: the parameter block's size and the
// offsets at which the recorded tensor maps sit in it.
//
// Usage: vit_fmha_test --cubin FILE [--layout]
// Built by the vit native build (models/hy4f/b200x8/hy4f-serve/tools/build-vit.py) from two halves of
// this file: nvcc with FlashInfer's flags (with vit_fmha_fi.cu), and the registration half as
// plain C++ (-DHY4_VIT_FMHA_TEST_REGISTRATION); linked with -cudart none.
#ifndef HY4F_VIT_FMHA_TEST_REGISTRATION
#include "vit_fmha_fi.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

// --------------------------------------------------------------------------- recording

namespace {

struct EncodeArgs {
  int dtype;
  unsigned rank;
  uint64_t addr;
  uint64_t dims[5];
  uint64_t strides[4];
  uint32_t box[5];
  uint32_t elem[5];
  int interleave, swizzle, l2, oob;
};

struct Launch {
  CUlaunchConfig config;
  std::vector<CUlaunchAttribute> attrs;
  std::vector<unsigned char> params;
  std::string function;
};

struct SetAttr {
  std::string function;
  int attr, value;
};

std::vector<EncodeArgs> g_encodes;
std::vector<std::vector<unsigned char>> g_maps;  // the canonical bytes each encode wrote
std::vector<Launch> g_launches;
std::vector<std::string> g_functions;  // index + 1 is the stand-in CUfunction handle
std::vector<SetAttr> g_set_attrs;
std::string g_cubin;                   // the pinned image, read from --cubin
int g_loads_pinned = 0, g_loads_other = 0;
int g_unexpected = 0;
const int kSmemOptin = 232448;  // B200 (sm_100) opt-in shared memory per block

std::string function_name(CUfunction f) {
  uintptr_t i = reinterpret_cast<uintptr_t>(f);
  if (i == 0 || i > g_functions.size()) return "<unknown>";
  return g_functions[i - 1];
}

void unexpected(const char* what) {
  std::fprintf(stderr, "unexpected CUDA call in the CPU check: %s\n", what);
  ++g_unexpected;
}

}  // namespace

// --------------------------------------------------------------------------- driver stand-ins

CUresult CUDAAPI cuGetErrorName(CUresult, const char** s) {
  *s = "stand-in";
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuGetErrorString(CUresult, const char** s) {
  *s = "stand-in";
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuCtxGetDevice(CUdevice* d) {
  *d = 0;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuDeviceGetAttribute(int* v, CUdevice_attribute a, CUdevice) {
  switch (a) {
    case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: *v = kSmemOptin; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: *v = 10; break;
    case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: *v = 0; break;
    default: unexpected("cuDeviceGetAttribute"); *v = 0;
  }
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuModuleLoadData(CUmodule* m, const void* image) {
  // Both loads (the library's own, FlashInfer's through the cubin supply) must be the pinned image.
  if (!g_cubin.empty() && std::memcmp(image, g_cubin.data(), g_cubin.size()) == 0) {
    ++g_loads_pinned;
  } else {
    ++g_loads_other;
  }
  *m = reinterpret_cast<CUmodule>(uintptr_t{0x1000});
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuModuleUnload(CUmodule) { return CUDA_SUCCESS; }
CUresult CUDAAPI cuModuleGetFunction(CUfunction* f, CUmodule, const char* name) {
  g_functions.push_back(name);
  *f = reinterpret_cast<CUfunction>(static_cast<uintptr_t>(g_functions.size()));
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuFuncSetAttribute(CUfunction f, CUfunction_attribute a, int v) {
  g_set_attrs.push_back({function_name(f), static_cast<int>(a), v});
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuFuncGetAttribute(int* v, CUfunction_attribute, CUfunction) {
  *v = 0;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuOccupancyMaxActiveClusters(int* n, CUfunction, const CUlaunchConfig*) {
  unexpected("cuOccupancyMaxActiveClusters");
  *n = 1;
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction f, void** params, void** extra) {
  Launch l;
  l.config = *config;
  l.attrs.assign(config->attrs, config->attrs + config->numAttrs);
  l.config.attrs = nullptr;
  const unsigned char* p = static_cast<const unsigned char*>(params[0]);
  l.params.assign(p, p + sizeof(KernelParams));
  l.function = function_name(f);
  if (extra) unexpected("cuLaunchKernelEx extra");
  g_launches.push_back(l);
  return CUDA_SUCCESS;
}
CUresult CUDAAPI cuTensorMapEncodeTiled(CUtensorMap* map, CUtensorMapDataType dtype, cuuint32_t rank, void* addr,
                                        const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box,
                                        const cuuint32_t* elem, CUtensorMapInterleave interleave,
                                        CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2,
                                        CUtensorMapFloatOOBfill oob) {
  EncodeArgs e{};
  e.dtype = dtype;
  e.rank = rank;
  e.addr = reinterpret_cast<uintptr_t>(addr);
  e.interleave = interleave;
  e.swizzle = swizzle;
  e.l2 = l2;
  e.oob = oob;
  if (rank < 1 || rank > 5) return CUDA_ERROR_INVALID_VALUE;
  for (unsigned i = 0; i < rank; ++i) {
    e.dims[i] = dims[i];
    e.box[i] = box[i];
    e.elem[i] = elem[i];
    if (dims[i] >= (uint64_t{1} << 32)) return CUDA_ERROR_INVALID_VALUE;
  }
  for (unsigned i = 0; i + 1 < rank; ++i) e.strides[i] = strides[i];
  g_encodes.push_back(e);
  // Canonical encoding of the arguments into the map (6 small fields, address, dims, strides,
  // box, element strides); the rest stays zero. Equal maps mean equal arguments.
  unsigned char* b = reinterpret_cast<unsigned char*>(map);
  std::memset(b, 0, sizeof(*map));
  size_t o = 0;
  auto put = [&](const void* src, size_t n) {
    std::memcpy(b + o, src, n);
    o += n;
  };
  unsigned char small[6] = {static_cast<unsigned char>(dtype), static_cast<unsigned char>(rank),
                            static_cast<unsigned char>(interleave), static_cast<unsigned char>(swizzle),
                            static_cast<unsigned char>(l2), static_cast<unsigned char>(oob)};
  put(small, 6);
  put(&e.addr, 8);
  for (int i = 0; i < 5; ++i) {
    uint32_t d = static_cast<uint32_t>(e.dims[i]);
    put(&d, 4);
  }
  put(e.strides, 32);
  put(e.box, 20);
  put(e.elem, 20);
  g_maps.emplace_back(b, b + sizeof(*map));
  return CUDA_SUCCESS;
}

// The runtime entries live in the plain C++ half of this file (HY4F_VIT_FMHA_TEST_REGISTRATION
// below), because nvcc's device pass already defines device-side versions of them.
extern "C" void hy4f_vit_fmha_test_unexpected(const char* what) { unexpected(what); }

// --------------------------------------------------------------------------- the check

namespace {

int g_failures = 0;

void fail(const std::string& what) {
  std::fprintf(stderr, "FAIL %s\n", what.c_str());
  ++g_failures;
}

struct Case {
  std::string name;
  std::vector<int32_t> seqs;  // per-sequence lengths
  int32_t heads_q = 16, heads_kv = 16;
  double scale = 0.11785113019775793;  // 72^-0.5
  int32_t pdl = 0;
};

struct Buffers {
  // Stand-in device addresses, 256-byte aligned and far apart; never dereferenced.
  uintptr_t qkv = 0x7f0000000000, o = 0x7f1000000000, cu_q = 0x7f2000000000, cu_kv = 0x7f2000001000,
            seq = 0x7f2000002000, scratch = 0x7f3000000000;
};

hy4f_vit_fmha_problem problem(const Case& c, const Buffers& b) {
  hy4f_vit_fmha_problem p{};
  p.qkv = reinterpret_cast<const void*>(b.qkv);
  p.o = reinterpret_cast<void*>(b.o);
  p.cu_seqlens_q = reinterpret_cast<const int32_t*>(b.cu_q);
  p.cu_seqlens_kv = reinterpret_cast<const int32_t*>(b.cu_kv);
  p.seq_lens_kv = reinterpret_cast<const int32_t*>(b.seq);
  p.batch = static_cast<int32_t>(c.seqs.size());
  for (int32_t s : c.seqs) {
    p.max_seq_len = std::max(p.max_seq_len, s);
    p.sum_seq_len += s;
  }
  p.heads_q = c.heads_q;
  p.heads_kv = c.heads_kv;
  p.softmax_scale = c.scale;
  p.sm_count = 148;
  p.enable_pdl = c.pdl;
  p.scratch = reinterpret_cast<void*>(b.scratch);
  return p;
}

// Runs `run`; with want_status 0 it must launch exactly once (returned in *out), otherwise not
// at all. The tensor maps it encoded go to *encodes, the index of the first map to *map_first.
template <class F>
bool one_launch(const std::string& name, F run, int want_status, Launch* out, std::vector<EncodeArgs>* encodes,
                size_t* map_first) {
  size_t before = g_launches.size(), enc = g_encodes.size();
  int status = run();
  if (status != want_status) {
    fail(name + ": status " + std::to_string(status) + ", expected " + std::to_string(want_status));
    return false;
  }
  size_t want = want_status == 0 ? 1 : 0;
  if (g_launches.size() != before + want) {
    fail(name + ": " + std::to_string(g_launches.size() - before) + " launches, expected " + std::to_string(want));
    return false;
  }
  if (want) *out = g_launches.back();
  encodes->assign(g_encodes.begin() + static_cast<std::ptrdiff_t>(enc), g_encodes.end());
  if (map_first) *map_first = enc;
  return true;
}

// The tensor maps against the packed-QKV layout. FlashInfer's encode order is Q, K, V, O; for each,
// the head dimension (128 BF16) is innermost and contiguous, and every other dimension is either of
// extent 1 or one of the expected (extent, byte stride) pairs.
void check_maps(const std::string& name, const hy4f_vit_fmha_problem& p, const std::vector<EncodeArgs>& e) {
  if (e.size() != 4) {
    fail(name + ": expected 4 tensor maps (Q, K, V, O), got " + std::to_string(e.size()));
    return;
  }
  const uint64_t head_bytes = HY4F_VIT_FMHA_HEAD_DIM * 2;
  const uint64_t row_bytes = static_cast<uint64_t>(p.heads_q + 2 * p.heads_kv) * head_bytes;
  const uint64_t tokens = static_cast<uint64_t>(p.sum_seq_len);
  const uint64_t hq = static_cast<uint64_t>(p.heads_q), hkv = static_cast<uint64_t>(p.heads_kv);
  const uint64_t base = reinterpret_cast<uintptr_t>(p.qkv);
  struct Want {
    const char* what;
    uint64_t addr;
    std::vector<std::pair<uint64_t, uint64_t>> outer;  // (extent, byte stride)
  };
  const Want want[4] = {
      {"Q", base, {{hq, head_bytes}, {tokens, row_bytes}}},
      {"K", base + hq * head_bytes, {{hkv, head_bytes}, {tokens, row_bytes}}},
      {"V", base + (hq + hkv) * head_bytes, {{hkv, head_bytes}, {tokens, row_bytes}}},
      {"O", reinterpret_cast<uintptr_t>(p.o), {{hkv, head_bytes}, {hq / hkv, hkv * head_bytes}, {tokens, hq * head_bytes}}},
  };
  for (int i = 0; i < 4; ++i) {
    const EncodeArgs& m = e[i];
    const std::string w = name + ": " + want[i].what + " tensor map";
    if (m.dtype != CU_TENSOR_MAP_DATA_TYPE_BFLOAT16) fail(w + " is not BF16");
    if (m.addr != want[i].addr) fail(w + " base address");
    if (m.rank < 2 || m.dims[0] != HY4F_VIT_FMHA_HEAD_DIM) fail(w + ": the head dimension is not innermost");
    std::vector<std::pair<uint64_t, uint64_t>> got;
    for (unsigned d = 1; d < m.rank; ++d) {
      if (m.dims[d] != 1) got.emplace_back(m.dims[d], m.strides[d - 1]);
    }
    std::vector<std::pair<uint64_t, uint64_t>> expect;
    for (const auto& pr : want[i].outer) {
      if (pr.first != 1) expect.push_back(pr);
    }
    std::sort(got.begin(), got.end());
    std::sort(expect.begin(), expect.end());
    if (got != expect) fail(w + ": outer extents and strides differ from the packed layout");
  }
}

// The parameter block's scalars, read through FlashInfer's own KernelParams.
void check_params(const std::string& name, const hy4f_vit_fmha_problem& p, const Launch& l) {
  KernelParams k;
  std::memcpy(static_cast<void*>(&k), l.params.data(), sizeof(k));
  const float scale_log2 = static_cast<float>(p.softmax_scale * flashinfer::math::log2e_d);
  const std::string w = name + ": parameter block ";
  if (k.mScaleSoftmaxLog2 != scale_log2) fail(w + "softmax scale");
  if (k.mOutputScale != 1.0f || k.ptrOutputScale || k.ptrScaleSoftmaxLog2) fail(w + "output scale");
  if (k.mNumHeadsQ != p.heads_q || k.mNumHeadsKv != p.heads_kv || k.mNumHeadsQPerKv != p.heads_q / p.heads_kv) {
    fail(w + "heads");
  }
  if (k.mBatchSize != p.batch || k.mMaxSeqLenQ != p.max_seq_len || k.mMaxSeqLenKv != p.max_seq_len ||
      k.mSumOfSeqLensQ != p.sum_seq_len || k.mSumOfSeqLensKv != p.sum_seq_len) {
    fail(w + "sequence lengths");
  }
  if (k.ptrO != p.o || k.ptrCumSeqLensQ != p.cu_seqlens_q || k.ptrCumSeqLensKv != p.cu_seqlens_kv ||
      k.ptrSeqLensKv != p.seq_lens_kv) {
    fail(w + "pointers");
  }
  if (k.ptrAttentionSinks || k.ptrCustomMask || k.ptrSoftmaxStats || k.ptrPageIdxKv) fail(w + "unused pointers set");
}

std::string read_file(const char* path) {
  std::ifstream f(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// Offsets of the recorded tensor maps inside a parameter block (where its bytes equal a map's).
std::vector<size_t> map_offsets(const Launch& l, size_t first, size_t count) {
  std::vector<size_t> out;
  for (size_t i = first; i < first + count && i < g_maps.size(); ++i) {
    const auto& m = g_maps[i];
    for (size_t off = 0; off + m.size() <= l.params.size(); off += 64) {
      if (std::memcmp(l.params.data() + off, m.data(), m.size()) == 0) {
        out.push_back(off);
        break;
      }
    }
  }
  return out;
}

}  // namespace

#ifndef HY4F_VIT_FMHA_TEST_NO_MAIN
int main(int argc, char** argv) {
  const char* cubin_path = nullptr;
  bool layout = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--cubin") == 0 && i + 1 < argc) {
      cubin_path = argv[++i];
    } else if (std::strcmp(argv[i], "--layout") == 0) {
      layout = true;
    } else {
      std::fprintf(stderr, "usage: vit_fmha_test --cubin FILE [--layout]\n");
      return 2;
    }
  }
  if (!cubin_path) {
    std::fprintf(stderr, "usage: vit_fmha_test --cubin FILE [--layout]\n");
    return 2;
  }
  g_cubin = read_file(cubin_path);
  const auto* m = hy4f_vit_fmha_detail::meta_row();
  if (!m || g_cubin.empty()) {
    std::printf("HY4F_VIT_FMHA_CHECK FAIL no metadata row for " HY4F_VIT_FMHA_KERNEL " or no cubin\n");
    return 1;
  }

  // A wrong image is refused before anything is loaded.
  hy4f_vit_fmha* f = nullptr;
  {
    std::string wrong = g_cubin;
    wrong[wrong.size() / 2] ^= 1;
    if (hy4f_vit_fmha_open(wrong.data(), wrong.size(), 0, &f) != HY4F_VIT_FMHA_ECUBIN || f) {
      fail("a cubin image with another sha256 is not refused");
    }
    if (g_loads_pinned + g_loads_other != 0) fail("a refused image was loaded");
  }
  int status = hy4f_vit_fmha_open(g_cubin.data(), g_cubin.size(), 0, &f);
  if (status || !f) {
    std::printf("HY4F_VIT_FMHA_CHECK FAIL hy4f_vit_fmha_open returned %d\n", status);
    return 1;
  }
  hy4f_vit_fmha* second = nullptr;
  if (hy4f_vit_fmha_open(g_cubin.data(), g_cubin.size(), 0, &second) == 0) fail("a second handle is accepted");
  if (g_functions.empty() || g_functions.back() != HY4F_VIT_FMHA_KERNEL) fail("open does not load " HY4F_VIT_FMHA_KERNEL);

  std::vector<Case> cases = {
      {"P16", {16}}, {"P768", {768}}, {"P3400", {3400}}, {"P4096", {4096}}, {"P16384", {16384}},
      {"P1", {1}}, {"P257", {257}}, {"B2_768_4096", {768, 4096}}, {"P768_pdl", {768}, 16, 16, 0.10206207261596575, 1},
      {"P768_gqa", {768}, 16, 4},
  };
  Buffers buf;
  std::string shapes;
  Launch sample;
  size_t sample_maps = 0;
  for (const Case& c : cases) {
    hy4f_vit_fmha_problem p = problem(c, buf);
    Launch l;
    std::vector<EncodeArgs> enc;
    size_t first = 0;
    if (!one_launch(c.name, [&] { return hy4f_vit_fmha_run(f, &p, nullptr); }, 0, &l, &enc, &first)) continue;
    if (l.function != HY4F_VIT_FMHA_KERNEL) fail(c.name + ": launched " + l.function);
    const CUlaunchConfig& x = l.config;
    const unsigned grid_x = static_cast<unsigned>((p.max_seq_len + m->mStepQ - 1) / m->mStepQ);
    if (x.gridDimX != grid_x || x.gridDimY != static_cast<unsigned>(p.heads_q) ||
        x.gridDimZ != static_cast<unsigned>(p.batch)) {
      fail(c.name + ": grid (" + std::to_string(x.gridDimX) + "," + std::to_string(x.gridDimY) + "," +
           std::to_string(x.gridDimZ) + ")");
    }
    if (x.blockDimX != static_cast<unsigned>(m->mThreadsPerCTA) || x.blockDimY != 1 || x.blockDimZ != 1) {
      fail(c.name + ": block");
    }
    if (x.sharedMemBytes != static_cast<unsigned>(m->mSharedMemBytes)) fail(c.name + ": dynamic shared memory");
    bool cluster_ok = false, pdl_ok = false;
    for (const CUlaunchAttribute& a : l.attrs) {
      if (a.id == CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION) {
        cluster_ok = a.value.clusterDim.x == 1 && a.value.clusterDim.y == 1 && a.value.clusterDim.z == 1;
      }
      if (a.id == CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION) {
        pdl_ok = static_cast<int>(a.value.programmaticStreamSerializationAllowed) == p.enable_pdl;
      }
    }
    if (!cluster_ok) fail(c.name + ": cluster is not (1, 1, 1)");
    if (!pdl_ok) fail(c.name + ": PDL attribute");
    check_maps(c.name, p, enc);
    check_params(c.name, p, l);
    if (c.name == "P768") {
      sample = l;
      sample_maps = first;
    }
    std::printf("case %-12s grid=(%u,%u,%u) block=%u smem=%u params=%zu\n", c.name.c_str(), x.gridDimX, x.gridDimY,
                x.gridDimZ, x.blockDimX, x.sharedMemBytes, l.params.size());
    shapes += (shapes.empty() ? "" : ",") + c.name;
  }
  if (layout) {
    std::vector<size_t> offs = map_offsets(sample, sample_maps, 4);
    std::printf("LAYOUT {\"struct_bytes\": %zu, \"tma_offsets\": [", sizeof(KernelParams));
    for (size_t i = 0; i < offs.size(); ++i) std::printf("%s%zu", i ? ", " : "", offs[i]);
    std::printf("]}\n");
    if (offs.size() != 4) fail("the four tensor maps were not all found in the parameter block");
  }

  // Both loads (the library's own, FlashInfer's) were the pinned image, and FlashInfer set the
  // shared memory opt-in on the kernel as the library did.
  if (g_loads_pinned != 2 || g_loads_other != 0) {
    fail("cubin loads: " + std::to_string(g_loads_pinned) + " of the pinned image, " + std::to_string(g_loads_other) +
         " of another");
  }
  int optins = 0;
  for (const SetAttr& s : g_set_attrs) {
    if (s.function == HY4F_VIT_FMHA_KERNEL && s.attr == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES &&
        s.value == m->mSharedMemBytes) {
      ++optins;
    } else {
      fail("an unexpected function attribute call on " + s.function);
    }
  }
  if (optins != 2) fail("the shared memory opt-in was set " + std::to_string(optins) + " times, expected 2");

  // Negative controls.
  int controls = 0;
  {
    Case c{"control", {768}};
    hy4f_vit_fmha_problem p = problem(c, buf);
    Launch l;
    std::vector<EncodeArgs> enc;
    // 1, 2. Another scheduler or mask: FlashInfer asks for another cubin, which is refused.
    const struct {
      const char* what;
      TileScheduler scheduler;
      TrtllmGenAttentionMaskType mask;
      const char* needle;
    } others[] = {{"Persistent", TileScheduler::Persistent, TrtllmGenAttentionMaskType::Dense, "PersistentContext"},
                  {"Causal", TileScheduler::Static, TrtllmGenAttentionMaskType::Causal, "Causal"}};
    for (const auto& o : others) {
      unsigned refused = hy4f_vit_fmha_detail::cubin_refusals();
      TllmGenFmhaRunnerParams r = hy4f_vit_fmha_detail::runner_params(p, o.scheduler, o.mask);
      if (one_launch(std::string("control ") + o.what, [&] { return hy4f_vit_fmha_detail::launch(f, r); },
                     HY4F_VIT_FMHA_ECUBIN, &l, &enc, nullptr) &&
          hy4f_vit_fmha_detail::cubin_refusals() == refused + 1 &&
          hy4f_vit_fmha_detail::last_refused_request().find(o.needle) != std::string::npos) {
        ++controls;
      } else {
        fail(std::string("control: the ") + o.what + " cubin request is not refused");
      }
    }
    // 3. A wrong softmax scale (128^-0.5) is caught by the parameter check.
    {
      hy4f_vit_fmha_problem q = p;
      q.softmax_scale = 0.08838834764831845;
      if (one_launch("control scale", [&] { return hy4f_vit_fmha_run(f, &q, nullptr); }, 0, &l, &enc, nullptr)) {
        int before = g_failures;
        check_params("control scale", p, l);
        if (g_failures > before) {
          g_failures = before;
          ++controls;
        } else {
          fail("control: a wrong scale is not caught");
        }
      }
    }
    // 4. A wrong K token stride is caught by the tensor-map check.
    {
      TllmGenFmhaRunnerParams r =
          hy4f_vit_fmha_detail::runner_params(p, TileScheduler::Static, TrtllmGenAttentionMaskType::Dense);
      r.kStrideKeysValues += 128;
      if (one_launch("control stride", [&] { return hy4f_vit_fmha_detail::launch(f, r); }, 0, &l, &enc, nullptr)) {
        int before = g_failures;
        check_maps("control stride", p, enc);
        if (g_failures > before) {
          g_failures = before;
          ++controls;
        } else {
          fail("control: a wrong K stride is not caught");
        }
      }
    }
    // 5, 6. Refused arguments: a misaligned tensor, a head ratio that does not divide.
    hy4f_vit_fmha_problem q = p;
    q.qkv = reinterpret_cast<const void*>(buf.qkv + 8);
    if (hy4f_vit_fmha_run(f, &q, nullptr) == HY4F_VIT_FMHA_EALIGN) ++controls;
    else fail("control: a misaligned qkv is not refused");
    q = p;
    q.heads_kv = 3;
    if (hy4f_vit_fmha_run(f, &q, nullptr) == HY4F_VIT_FMHA_EINVAL) ++controls;
    else fail("control: heads_q % heads_kv != 0 is not refused");
  }
  hy4f_vit_fmha_close(f);

  hy4f_vit_fmha_info info;
  hy4f_vit_fmha_describe(&info);
  if (info.shared_bytes != static_cast<unsigned>(m->mSharedMemBytes) ||
      info.threads != static_cast<unsigned>(m->mThreadsPerCTA) || info.params_bytes != sizeof(KernelParams) ||
      hy4f_vit_fmha_params_bytes() != sizeof(KernelParams)) {
    fail("describe / params_bytes");
  }
  if (g_unexpected) fail(std::to_string(g_unexpected) + " unexpected CUDA calls");
  if (g_failures) {
    std::printf("HY4F_VIT_FMHA_CHECK FAIL failures=%d\n", g_failures);
    return 1;
  }
  std::printf("HY4F_VIT_FMHA_CHECK PASS shapes=%s kernel=%s threads=%d smem=%d params_bytes=%zu controls=%d\n",
              shapes.c_str(), HY4F_VIT_FMHA_KERNEL, m->mThreadsPerCTA, m->mSharedMemBytes, sizeof(KernelParams),
              controls);
  return 0;
}
#endif  // HY4F_VIT_FMHA_TEST_NO_MAIN

#else  // HY4F_VIT_FMHA_TEST_REGISTRATION

// The same file compiled a second time as plain C++ (-DHY4_VIT_FMHA_TEST_REGISTRATION): stand-ins
// for nvcc's host-side registration of the device function FlashInfer's headers define
// (ComputeLSEFromMDKernel, lse.cuh) and for the runtime entries FlashInfer's host code calls.
// Registration does nothing; a launch through them is never expected and aborts. They live in
// their own translation unit because nvcc's generated stub declares them itself.
#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime_api.h>

extern "C" void hy4f_vit_fmha_test_unexpected(const char* what);

extern "C" {
// FlashInfer's getSMVersion (trtllm/common.h) and its kernel factory ask for device 0's compute
// capability: SM 10.0.
cudaError_t cudaGetDevice(int* d) {
  *d = 0;
  return cudaSuccess;
}
cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {
  if (a == cudaDevAttrComputeCapabilityMajor) {
    *v = 10;
  } else if (a == cudaDevAttrComputeCapabilityMinor) {
    *v = 0;
  } else {
    hy4f_vit_fmha_test_unexpected("cudaDeviceGetAttribute");
    *v = 0;
  }
  return cudaSuccess;
}
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "stand-in"; }
cudaError_t cudaLaunchKernelExC(const cudaLaunchConfig_t*, const void*, void**) {
  hy4f_vit_fmha_test_unexpected("cudaLaunchKernelExC");
  return cudaErrorNotSupported;
}
static void* g_fat_handle = nullptr;
void** __cudaRegisterFatBinary(void*) { return &g_fat_handle; }
void __cudaRegisterFatBinaryEnd(void**) {}
void __cudaUnregisterFatBinary(void**) {}
void __cudaRegisterFunction(void**, const char*, char*, const char*, int, void*, void*, void*, void*, int*) {}
void __cudaRegisterVar(void**, char*, char*, const char*, int, size_t, int, int) {}
static void never(const char* what) {
  std::fprintf(stderr, "unexpected CUDA launch entry in the CPU check: %s\n", what);
  std::abort();
}
unsigned __cudaPushCallConfiguration(void) {
  never("__cudaPushCallConfiguration");
  return 0;
}
int __cudaPopCallConfiguration(void) {
  never("__cudaPopCallConfiguration");
  return 1;
}
cudaError_t cudaLaunchKernel(const void*, dim3, dim3, void**, size_t, cudaStream_t) {
  never("cudaLaunchKernel");
  return cudaErrorNotSupported;
}
// The launch entries of CUDA 13's generated device stubs (crt/host_runtime.h); never called.
int __cudaLaunchKernel(void) {
  never("__cudaLaunchKernel");
  return 1;
}
int __cudaGetKernel(void) {
  never("__cudaGetKernel");
  return 1;
}
}

#endif  // HY4F_VIT_FMHA_TEST_REGISTRATION
