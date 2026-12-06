/* P2-M2/P2-M3 pre-work: can our own process drive the vendored trtllm-gen FP4
 * MoE cubins without torch, without tvm_ffi and without python?
 *
 * This is the route-(B) prototype. It links the *vendored* trtllm-gen
 * "export interface" headers that ship next to the cubins
 * (vendor/flashinfer/0.6.16.post3/100a/cubins/<artifact>/batched_gemm-<hash>/include)
 * and replaces the single python-coupled symbol the vendored loader needs
 * (`flashinfer::trtllm_cubin_loader::getCubin`) with a plain file read.
 *
 * Modes
 *   --dry-run   (default) no CUDA driver call at all. Prints the kernel ABI
 *               table, decodes the parameter block size out of each cubin's
 *               embedded PTX, selects the config for our shape out of the
 *               vendored 3418-entry manifest, builds and validates the routing
 *               plan, and computes grid/block/cluster/workspace. Exits non-zero
 *               if any self-check fails.
 *   --load      needs a GPU. cuModuleLoadData + cuModuleGetFunction +
 *               cuFuncGetAttribute on every vendored cubin, compared against
 *               the manifest metadata.
 *   --launch    needs a GPU. Full route-(B) launch of GEMM1 (gate|up, swiGlu
 *               fused) and/or GEMM2 (down projection) at the short-cell shape:
 *               real top-k routing -> padded layout -> BatchedGemmData ->
 *               batchedGemm::BatchedGemmInterface::run(), the same call
 *               flashinfer's trtllm_batched_gemm_runner.cu:381 makes.
 *
 * Knobs (both modes): --numtokens N (tokens, default 64), --experts E
 *   (default 32), --gemm 1|2|both, --route real|synthetic (synthetic = the M2
 *   control maps), --scalars perexpert|scalar (scalar = the M2 control, one
 *   float instead of one per expert), --slack N (extra int32 at the tail of
 *   every routing buffer, default 8), --quant emitted|synthetic (emitted = fill
 *   A/B/SfA/SfB/SfC from OUR block-32 quantizer and scale emitters, the M3
 *   wiring; synthetic = the M2 zero fill), --sfpad BYTES (extra tail bytes on
 *   the SfB/SfC allocations, for a sanitizer bisect of the exact-size buffers),
 *   --device-quant 0|1 (nvcc builds only: run the device quantizer and memcmp
 *   it against the CPU twin before the launch).
 *
 * M3 numeric layer: p2-m3-mx-quant.h in this directory. The scale-factor
 * layouts follow the *pinned configs'* manifest options, probed through the
 * vendored headers:
 *   GEMM1 mSfLayoutA=R128c4, mSfLayoutB=Linear, mSfLayoutC=R8c4
 *   GEMM2 mSfLayoutA=R128c4, mSfLayoutB=R8c4,   mSfLayoutC=R8c4 (C is bf16)
 * so A is emitted R128c4, GEMM1's activation scales are the linear [T, K/32]
 * contract, and C / GEMM2's B use R8c4. See the M3 report for the probe and for
 * why GEMM1's C scale is R8c4 rather than R128c4.
 *
 * Build: ./p2-m2-build.sh   (host-only TU; nvcc or g++ both work)
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <cuda.h>
#include <cuda_runtime_api.h>

// The M3 numeric layer: block-32 MX quantizer (CPU twin + device kernel),
// Linear/R8c4/R128c4 scale emitters and the linear [T, K/32] contract.
#include "p2-m3-mx-quant.h"

// The vendored launcher is header-only. TLLM_GEN_EXPORT_INTERFACE selects the
// cubin path (instead of the nvcc/nvrtc path), TLLM_GEN_EXPORT_FLASHINFER
// selects the flashinfer meta manifest + the file-based cubin loader, and
// TLLM_GEN_GEMM_CUBIN_PATH is the compile-time artifact directory that
// flashinfer bakes into its .so (build.ninja:76).
#include <flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/BatchedGemmInterface.h>

namespace btg = batchedGemm::batchedGemm;
namespace tgen = batchedGemm::trtllm::gen;

// ---------------------------------------------------------------------------
// The one python-coupled symbol. flashinfer implements this by calling back
// into python (`flashinfer.jit.cubin_loader.get_artifact`); we read the file.
// 12 lines, no dependencies.
// ---------------------------------------------------------------------------
namespace flashinfer::trtllm_cubin_loader {
std::string getCubin(std::string const& kernelName, std::string const& sha256) {
  const char* root = std::getenv("P2M2_CUBIN_ROOT");
  std::string path = (root ? std::string(root) : std::string(".")) + "/" + kernelName;
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    std::fprintf(stderr, "[cubin] MISSING %s (sha256 arg '%s' ignored)\n", path.c_str(),
                 sha256.c_str());
    return std::string();
  }
  std::fseek(f, 0, SEEK_END);
  long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::string bytes(static_cast<size_t>(n), '\0');
  size_t got = std::fread(&bytes[0], 1, bytes.size(), f);
  std::fclose(f);
  if (static_cast<long>(got) != n) {
    return std::string();
  }
  return bytes;
}
}  // namespace flashinfer::trtllm_cubin_loader

// ---------------------------------------------------------------------------
// Minimal ELF64 reader: enough to pull the embedded PTX back out of a cubin.
// A cubin is an ELF with the PTX kept verbatim in .nv_debug_ptx_txt, which is
// how we read the kernel signature without a GPU.
// ---------------------------------------------------------------------------
namespace {

struct ElfSection {
  std::string name;
  uint64_t off{0};
  uint64_t size{0};
};

std::vector<ElfSection> readElfSections(std::string const& bytes) {
  std::vector<ElfSection> out;
  if (bytes.size() < 64 || bytes[0] != 0x7f || bytes[1] != 'E') {
    return out;
  }
  auto u16 = [&](size_t o) { return *reinterpret_cast<const uint16_t*>(bytes.data() + o); };
  auto u64 = [&](size_t o) { return *reinterpret_cast<const uint64_t*>(bytes.data() + o); };
  uint64_t shoff = u64(0x28);
  uint16_t shentsize = u16(0x3a), shnum = u16(0x3c), shstrndx = u16(0x3e);
  if (shoff == 0 || shnum == 0 || shoff + uint64_t(shentsize) * shnum > bytes.size()) {
    return out;
  }
  auto field64 = [&](size_t base, size_t idx) {
    return *reinterpret_cast<const uint64_t*>(bytes.data() + base + idx * 8);
  };
  auto field32 = [&](size_t base, size_t idx) {
    return *reinterpret_cast<const uint32_t*>(bytes.data() + base + idx * 4);
  };
  std::vector<std::pair<uint32_t, std::pair<uint64_t, uint64_t>>> raw;
  for (uint16_t i = 0; i < shnum; ++i) {
    size_t b = shoff + size_t(i) * shentsize;
    // Elf64_Shdr: name(4) type(4) flags(8) addr(8) offset(8) size(8) ...
    // Elf64_Shdr byte offsets: sh_name 0, sh_type 4, sh_flags 8, sh_addr 16,
    // sh_offset 24, sh_size 32 -> u64 indices 3 and 4.
    raw.push_back({field32(b, 0), {field64(b, 3), field64(b, 4)}});
  }
  uint64_t strOff = raw[shstrndx].second.first;
  for (auto const& r : raw) {
    if (strOff + r.first >= bytes.size()) {
      continue;
    }
    const char* s = bytes.c_str() + strOff + r.first;
    out.push_back({std::string(s, ::strnlen(s, 256)), r.second.first, r.second.second});
  }
  return out;
}

bool sliceOf(std::string const& bytes, std::vector<ElfSection> const& secs, char const* want,
             std::string* out) {
  for (auto const& s : secs) {
    if (s.name == want && s.off + s.size <= bytes.size()) {
      out->assign(bytes, s.off, s.size);
      return true;
    }
  }
  return false;
}

// One kernel as described by its own PTX.
struct PtxKernel {
  std::vector<std::string> entries;  // .entry <name>( ... )
  std::string paramName;             // ".param .align N .b8 <name>_param_0[SIZE]"
  size_t paramAlign{0};
  size_t paramBytes{0};
  std::string maxntid;  // ".maxntid x, y, z" body
  std::string target;   // ".target sm_100f"
};

bool extractPtxKernel(std::string const& cubinBytes, PtxKernel* k) {
  auto secs = readElfSections(cubinBytes);
  std::string ptx;
  if (!sliceOf(cubinBytes, secs, ".nv_debug_ptx_txt", &ptx)) {
    return false;
  }
  size_t t = ptx.find(".target ");
  if (t != std::string::npos) {
    k->target = ptx.substr(t + 8, ptx.find_first_of(" \n", t + 8) - (t + 8));
  }
  size_t e = 0;
  while ((e = ptx.find(".entry ", e)) != std::string::npos) {
    size_t b = e + 7;
    while (b < ptx.size() && ptx[b] == ' ') ++b;
    size_t end = ptx.find_first_of("( \n", b);
    k->entries.push_back(ptx.substr(b, end - b));
    e = end;
  }
  size_t p = ptx.find(".param .align ");
  if (p != std::string::npos) {
    size_t q = p + 14;
    k->paramAlign = ::strtoul(ptx.c_str() + q, nullptr, 10);
    size_t br = ptx.find(']', q);
    size_t lb = ptx.rfind('[', br);
    if (br != std::string::npos && lb != std::string::npos) {
      k->paramBytes = ::strtoul(ptx.c_str() + lb + 1, nullptr, 10);
      size_t nb = ptx.rfind("_param_0", lb);
      size_t s = ptx.rfind(".b8 ", nb);
      if (nb != std::string::npos && s != std::string::npos) {
        k->paramName = ptx.substr(s + 4, nb - (s + 4));
      }
    }
  }
  size_t m = ptx.find(".maxntid ");
  if (m != std::string::npos) {
    k->maxntid = ptx.substr(m + 9, ptx.find('\n', m) - (m + 9));
  }
  return true;
}

// ---------------------------------------------------------------------------
// The measured short-cell shape (P2-M0/M1): 64 tokens, top_k 6 -> 384 pairs,
// 32 local experts, hidden 4096, intermediate 2048, block-32 MXFP8 act /
// MXFP4 weights.
// ---------------------------------------------------------------------------
constexpr int kTokens = 64;
constexpr int kTopK = 6;
constexpr int kPairs = kTokens * kTopK;
constexpr int kLocalExperts = 32;
constexpr int kHidden = 4096;
constexpr int kIntermediate = 2048;

struct CubinCase {
  char const* label;      // COVERAGE.tsv config
  char const* fileName;   // cubin under the artifact dir
  int m, n, k;            // GemmMNK the launcher reports (see COVERAGE.tsv evidence)
};

// GEMM1 = activations x gate|up weights (swiGlu fused into the epilogue),
// GEMM2 = intermediate x down weights. Both are transposeMmaOutput so the
// kernel's M is the weight's output-channel dim and its N is the token dim
// (trtllm_batched_gemm_runner.cu:331-332).
const CubinCase kCases[] = {
    {"primary_short_cell/gemm1",
     "Bmm_MxE4m3_MxE2m1MxE4m3_Fp32_Ab32_Bb32_Cb32_t128x8x512u2_s3_et128x8_m128x8x32_c1x1x1_rM_"
     "TN_transOut_schPd2x1x2x3_biasFp32M_bN_tma_ldgstsSf_rgTma_clmp_swiGlu_dynB_sm100f.cubin",
     kTokens, 2 * kIntermediate, kHidden},
    {"primary_short_cell/gemm2",
     "Bmm_Bfloat16_MxE2m1MxE4m3_Fp32_Ab32_Bb32_t128x8x512u2_s3_et128x8_m128x8x32_c1x1x1_rM_TN_"
     "transOut_schPd2x1x2x3_biasFp32M_bN_rgTma_clmp_dynB_sm100f.cubin",
     kTokens, kHidden, kIntermediate},
};

#ifndef TLLM_GEN_GEMM_CUBIN_PATH
#error "build with -DTLLM_GEN_GEMM_CUBIN_PATH=\"<artifact-dir>/\" (p2-m2-build.sh does)"
#endif
// Exactly the compile-time prefix the loader joins to "<FunctionName>.cubin".
constexpr char kArtifactPrefix[] = TLLM_GEN_GEMM_CUBIN_PATH;

std::string rootDir() {
  const char* r = std::getenv("P2M2_CUBIN_ROOT");
  return r ? std::string(r) : std::string(".");
}

// The loader names files "<TLLM_GEN_GEMM_CUBIN_PATH>/<FunctionName>.cubin" after
// upper-casing the first character of the function name (GemmOptions.h:2821-2827).
std::string functionNameOf(std::string const& file) {
  std::string fn = file.substr(0, file.size() - 6);  // drop ".cubin"
  fn[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(fn[0])));
  return fn;
}

bool readFile(std::string const& path, std::string* out) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  std::fseek(f, 0, SEEK_END);
  long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  out->resize(static_cast<size_t>(n));
  size_t got = std::fread(&(*out)[0], 1, out->size(), f);
  std::fclose(f);
  return static_cast<long>(got) == n;
}

int g_failures = 0;
void check(bool ok, char const* what, std::string const& detail = std::string()) {
  std::printf("  [%s] %s%s%s\n", ok ? " ok " : "FAIL", what, detail.empty() ? "" : " ",
              detail.c_str());
  if (!ok) ++g_failures;
}

char const* archName(tgen::CudaArch a) {
  switch (a) {
    case tgen::CudaArch::Sm90a: return "Sm90a";
    case tgen::CudaArch::Sm100a: return "Sm100a";
    case tgen::CudaArch::Sm100f: return "Sm100f";
    case tgen::CudaArch::Sm103a: return "Sm103a";
    default: return "other";
  }
}

std::string fmt(char const* f, ...) {
  char buf[1024];
  va_list ap;
  va_start(ap, f);
  std::vsnprintf(buf, sizeof(buf), f, ap);
  va_end(ap);
  return std::string(buf);
}

// ---------------------------------------------------------------------------
// Shape knobs shared by --dry-run and --launch.
// ---------------------------------------------------------------------------
struct LaunchOpts {
  int numTokens{64};           // tokens in the cell; routed pairs = numTokens * kTopK
  int experts{kLocalExperts};  // local experts (= GEMM batches)
  bool gemm1{true};
  bool gemm2{true};
  bool syntheticRoute{false};   // reproduce the M2 synthetic maps (A/B control)
  bool perExpertScalars{true};  // per-expert clamp/alpha/beta vs one scalar each
  int slack{8};                 // extra int32 at the tail of every routing buffer
  bool emittedScales{true};     // M3: fill A/B/SfA/SfB/SfC from our quantizer
  int sfPad{0};                 // extra tail bytes on SfB/SfC (sanitizer bisect)
  bool deviceQuant{true};       // nvcc builds: memcmp the device quantizer first
  // M4 parity instrument: dump the operands, or reload them and run the chain
  // on exactly those bytes (see p2-m4-parity.h).
  std::string parityDumpDir;
  std::string parityInputDir;
  std::string parityOutFile;
  bool parityCpuOnly{false};
};

int32_t divUp(int32_t v, int32_t m) { return (v + m - 1) / m; }
int32_t divUpMul(int32_t v, int32_t m) { return divUp(v, m) * m; }

// Upper bound on the number of token-dimension CTAs over every possible top-k
// token distribution: one token per expert first, then greedily pour the rest
// into buckets of tileN (flashinfer runner.h:97-123). This is the value the
// launcher must pass as mMaxNumCtasInTokenDim, and therefore grid.y.
int32_t getMaxNumCtasInBatchDim(int32_t numTokens, int32_t topK, int32_t experts, int32_t tileN) {
  int32_t remaining = numTokens * topK;
  int32_t const filled = std::min(experts, remaining);
  int32_t maxCtas = filled;
  remaining -= filled;
  if (remaining > 0) maxCtas += remaining / tileN;
  return maxCtas;
}

// Deterministic score hash for the top-k. The map only depends on *which*
// experts a token picks, so a hash score is enough; no softmax and no RNG.
uint32_t hash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// Everything the kernel reads about the routing, derived from one bucket list.
struct RoutingPlan {
  int32_t numTokens{0}, topK{0}, experts{0}, tileN{0};
  int32_t pairs{0};
  int32_t paddedTokens{0};      // sum_e divUpMul(N_e, tileN)
  int32_t numNonExitingCtas{0}; // active token-dim CTAs = paddedTokens / tileN
  int32_t maxCtas{0};           // mMaxNumCtasInTokenDim (grid.y)
  int32_t bufTokens{0};         // padded-layout rows to allocate
  bool synthetic{false};
  std::vector<int32_t> counts;      // per expert
  std::vector<uint8_t> realRow;     // padded row -> 1 when it holds a real token
  std::vector<int32_t> routeMap;    // padded row -> token row (unpadded B)
  std::vector<int32_t> ctaBatch;    // CTA -> expert
  std::vector<int32_t> ctaMnLimit;  // CTA -> expanded token limit
};

// Real routing: top-k over a deterministic [numTokens, experts] score matrix,
// expert-major buckets in ascending token order (what a histogram scatter
// produces), then the padded layout the batched GEMM contract asks for.
RoutingPlan makeRealPlan(LaunchOpts const& o, int32_t tileN) {
  RoutingPlan p;
  p.numTokens = o.numTokens;
  p.topK = std::min(kTopK, o.experts);  // top_k cannot exceed the expert count
  p.experts = o.experts;
  p.tileN = tileN;
  p.pairs = p.numTokens * p.topK;
  p.synthetic = false;
  p.maxCtas = getMaxNumCtasInBatchDim(p.numTokens, p.topK, p.experts, tileN);
  p.counts.assign(p.experts, 0);

  std::vector<std::vector<int32_t>> buckets(static_cast<size_t>(p.experts));
  std::vector<std::pair<uint32_t, int32_t>> scored(static_cast<size_t>(p.experts));
  int32_t const topK = p.topK;
  for (int32_t t = 0; t < p.numTokens; ++t) {
    for (int32_t e = 0; e < p.experts; ++e) {
      scored[e] = {hash32(static_cast<uint32_t>(t) * 0x9E3779B1u ^
                          static_cast<uint32_t>(e) * 0x85EBCA77u),
                   e};
    }
    std::sort(scored.begin(), scored.end(), [](auto const& a, auto const& b) {
      return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    for (int32_t k = 0; k < topK; ++k) buckets[scored[k].second].push_back(t);
  }
  for (int32_t e = 0; e < p.experts; ++e) {
    p.counts[e] = static_cast<int32_t>(buckets[e].size());
    std::sort(buckets[e].begin(), buckets[e].end());
  }

  // Padded layout: each expert gets divUpMul(N_e, tileN) rows, and its own
  // token-dim CTAs. routeMap is indexed by the expanded padded row; padding
  // rows are never gathered (the MnLimit guard stops before them) and stay 0.
  p.routeMap.assign(static_cast<size_t>(p.maxCtas) * tileN, 0);
  p.realRow.assign(static_cast<size_t>(p.maxCtas) * tileN, 0);
  p.ctaBatch.assign(static_cast<size_t>(p.maxCtas), 0);
  p.ctaMnLimit.assign(static_cast<size_t>(p.maxCtas), 0);
  int32_t expanded = 0;
  int32_t cta = 0;
  for (int32_t e = 0; e < p.experts; ++e) {
    int32_t const n = p.counts[e];
    int32_t const padded = divUpMul(n, tileN);
    for (int32_t i = 0; i < n; ++i) {
      p.routeMap[static_cast<size_t>(expanded + i)] = buckets[e][i];
      p.realRow[static_cast<size_t>(expanded + i)] = 1;
    }
    for (int32_t i = 0; i < padded / tileN; ++i) {
      p.ctaBatch[cta] = e;
      p.ctaMnLimit[cta] = std::min(expanded + (i + 1) * tileN, expanded + n);
      ++cta;
    }
    expanded += padded;
  }
  p.paddedTokens = expanded;
  p.numNonExitingCtas = cta;
  p.bufTokens = p.maxCtas * tileN;
  return p;
}

// The M2 synthetic maps, kept as the A/B control. It carries the two M2
// mistakes on purpose: a 128-row tile in the token dimension (the token dim is
// tileN=8, so only 32 of the 76 CTAs this distribution needs were launched) and
// a routeMap full of batch indices rather than token rows.
RoutingPlan makeSyntheticPlan(LaunchOpts const& o, int32_t tileN) {
  RoutingPlan p;
  p.numTokens = o.numTokens;
  p.topK = std::min(kTopK, o.experts);  // top_k cannot exceed the expert count
  p.experts = o.experts;
  p.tileN = tileN;
  p.pairs = p.numTokens * p.topK;
  p.synthetic = true;
  int32_t const cgaTile = 128;
  int32_t const rowsPerExpert = p.pairs / p.experts;
  int32_t const tilesPerExpert = divUp(rowsPerExpert, cgaTile);
  p.maxCtas = p.experts * tilesPerExpert;
  p.paddedTokens = p.maxCtas * cgaTile;
  p.numNonExitingCtas = p.maxCtas;
  p.bufTokens = p.paddedTokens;
  p.routeMap.resize(static_cast<size_t>(p.paddedTokens));
  p.realRow.assign(static_cast<size_t>(p.paddedTokens), 1);
  for (int32_t i = 0; i < p.paddedTokens; ++i) p.routeMap[i] = i / cgaTile;
  p.ctaBatch.resize(static_cast<size_t>(p.maxCtas));
  p.ctaMnLimit.resize(static_cast<size_t>(p.maxCtas));
  for (int32_t i = 0; i < p.maxCtas; ++i) {
    p.ctaBatch[i] = i;
    p.ctaMnLimit[i] = std::min((i + 1) * cgaTile, i * cgaTile + rowsPerExpert);
  }
  return p;
}

RoutingPlan makePlan(LaunchOpts const& o, int32_t tileN) {
  return o.syntheticRoute ? makeSyntheticPlan(o, tileN) : makeRealPlan(o, tileN);
}

// Self-checks for the routing contract. No GPU needed, so --dry-run runs them.
void checkPlan(RoutingPlan const& p) {
  check(p.maxCtas > 0 && p.maxCtas <= ::batchedGemm::KernelParams::MaxNumCtas,
        "mMaxNumCtasInTokenDim within the launcher's MaxNumCtas",
        fmt("(%d <= %d)", p.maxCtas, ::batchedGemm::KernelParams::MaxNumCtas));
  check(static_cast<int32_t>(p.routeMap.size()) ==
            (p.synthetic ? p.paddedTokens : p.maxCtas * p.tileN),
        "routeMap length is the documented contract",
        fmt("(%zu entries, paddedTokens %d, maxCtas*tileN %d)", p.routeMap.size(), p.paddedTokens,
            p.maxCtas * p.tileN));
  check(static_cast<int32_t>(p.ctaBatch.size()) == p.maxCtas, "ctaIdxXyToBatchIdx is maxCtas long");
  check(static_cast<int32_t>(p.ctaMnLimit.size()) == p.maxCtas, "ctaIdxXyToMnLimit is maxCtas long");
  int32_t badRoute = 0, badBatch = 0, badLimit = 0, badTail = 0;
  for (size_t i = 0; i < p.routeMap.size(); ++i) {
    if (p.routeMap[i] < 0 || p.routeMap[i] >= p.numTokens) ++badRoute;
  }
  // CTA entries past ptrNumNonExitingCtas are never read (the kernel early-exits
  // on ctaIdx >= numNonExitingCtas), so they stay zero and are checked apart.
  for (int32_t i = 0; i < p.numNonExitingCtas; ++i) {
    if (p.ctaBatch[i] < 0 || p.ctaBatch[i] >= p.experts) ++badBatch;
    if (p.ctaMnLimit[i] <= i * p.tileN || p.ctaMnLimit[i] > p.paddedTokens) ++badLimit;
    if (i > 0 && p.ctaMnLimit[i] < p.ctaMnLimit[i - 1]) ++badLimit;
    if (i > 0 && p.ctaBatch[i] < p.ctaBatch[i - 1]) ++badBatch;
  }
  for (int32_t i = p.numNonExitingCtas; i < p.maxCtas; ++i) {
    if (p.ctaBatch[i] != 0 || p.ctaMnLimit[i] != 0) ++badTail;
  }
  check(badRoute == 0, "routeMap values are token rows in [0, numTokens)", fmt("(%d bad)", badRoute));
  check(badBatch == 0, "ctaIdxXyToBatchIdx is a non-decreasing expert index", fmt("(%d bad)", badBatch));
  check(badLimit == 0, "ctaIdxXyToMnLimit is non-decreasing, inside (cta*tileN, paddedTokens]",
        fmt("(%d bad)", badLimit));
  check(badTail == 0, "CTA map entries past numNonExitingCtas are zero", fmt("(%d bad)", badTail));
  if (!p.synthetic) {
    check(p.paddedTokens == p.numNonExitingCtas * p.tileN,
          "paddedTokens == numNonExitingCtas * tileN",
          fmt("(%d == %d * %d)", p.paddedTokens, p.numNonExitingCtas, p.tileN));
    check(p.paddedTokens <= p.maxCtas * p.tileN, "paddedTokens within the greedy bound",
          fmt("(%d <= %d)", p.paddedTokens, p.maxCtas * p.tileN));
    check(p.numNonExitingCtas <= p.maxCtas, "active CTAs within grid.y",
          fmt("(%d <= %d)", p.numNonExitingCtas, p.maxCtas));
  }
}

void printPlan(RoutingPlan const& p, LaunchOpts const& o) {
  std::printf("  plan: route=%s tokens=%d topK=%d experts=%d pairs=%d tileN=%d\n",
              p.synthetic ? "synthetic-M2" : "real-topk", p.numTokens, p.topK, p.experts, p.pairs,
              p.tileN);
  std::printf("  plan: paddedTokens=%d activeCtas=%d maxCtas=%d scalars=%s slack=%d\n",
              p.paddedTokens, p.numNonExitingCtas, p.maxCtas,
              o.perExpertScalars ? "per-expert" : "single-scalar(M2)", o.slack);
  std::printf("  plan: counts=[");
  for (size_t i = 0; i < p.counts.size(); ++i) std::printf("%s%d", i ? " " : "", p.counts[i]);
  std::printf("]\n  plan: routeMap[0..7]=[");
  for (size_t i = 0; i < p.routeMap.size() && i < 8; ++i) std::printf("%s%d", i ? " " : "", p.routeMap[i]);
  std::printf("] ctaBatch[0..7]=[");
  for (size_t i = 0; i < p.ctaBatch.size() && i < 8; ++i) std::printf("%s%d", i ? " " : "", p.ctaBatch[i]);
  std::printf("] ctaMnLimit[0..7]=[");
  for (size_t i = 0; i < p.ctaMnLimit.size() && i < 8; ++i) std::printf("%s%d", i ? " " : "", p.ctaMnLimit[i]);
  std::printf("]\n");
}

// Device-byte budget for one GEMM, from the *pinned configs'* scale layouts
// (probed through the vendored manifest; see the file comment) and the
// descriptor extents in KernelParams.h:setKernelParams.
//
//   A      = numBatches * M * K * 4 bit      MXFP4 weight stack
//   SfA    = R128c4(E*M, K)  (b=32)          one UE8M0 byte per 32 elements
//   B      = rowsB * K                       E4M3 activations
//   SfB    = GEMM1: linear [numTokens, K/32] (the routed SF path reads
//                    ptrSfB with token rows: KernelParamsDecl.h:338-355 +
//                    BatchedGemmOptions.h:596-604, "tokens need SF linear
//                    layout when being routed")
//            GEMM2: R8c4 over the padded token extent, because the dynamic
//                    batch makes paddedTokensInBatchDim = maxCtas*tileN
//                    (KernelParams.h:548-552)
//   C      = rowsBuf * M * sizeof(C dtype)   (fused gated act halves the store)
//   SfC    = GEMM1: R8c4 over the padded token rows, inner = M/2
//            GEMM2: none (C is bf16)
//
// The GEMM1 SfC inner extent is M/2, not M, and that is now read out of the
// kernel's own PTX rather than guessed. The epilogue's scale store computes
//   offset = 512*(row/8) + 32*(col/128) + 4*(row%8) + (col/32)%4
// with the inner-group stride taken from `nm/2` (KernelParams.h:561 sets
// params.nm = options.mM for batchN), which is R8c4 [paddedRows, M/2].
struct CaseSizes {
  int64_t rowsBuf{0}, rowsB{0}, sfRowsB{0}, sfRowsC{0};
  size_t bytesA{0}, bytesSfA{0}, bytesB{0}, bytesSfB{0}, bytesC{0}, bytesSfC{0};
  p2m3::SfLayout layoutSfB{p2m3::SfLayout::Linear};
  p2m3::SfLayout layoutSfC{p2m3::SfLayout::R8c4};
};

CaseSizes caseSizes(CubinCase const& c, RoutingPlan const& p, bool gemm1) {
  CaseSizes s;
  int64_t const E = p.experts;
  int64_t const M = c.n;
  int64_t const K = c.k;
  s.rowsBuf = p.bufTokens;
  s.rowsB = gemm1 ? p.numTokens : s.rowsBuf;
  s.bytesA = static_cast<size_t>(E * M * K / 2);
  s.bytesSfA = static_cast<size_t>(p2m3::sf_bytes(p2m3::SfLayout::R128c4, E * M, K));
  s.bytesB = static_cast<size_t>(s.rowsB * K);
  s.bytesC = static_cast<size_t>(s.rowsBuf * M * (gemm1 ? 1 : 2));
  if (gemm1) {
    s.layoutSfB = p2m3::SfLayout::Linear;
    s.sfRowsB = p.numTokens;
    s.layoutSfC = p2m3::SfLayout::R8c4;
    s.sfRowsC = s.rowsBuf;
    s.bytesSfC = static_cast<size_t>(p2m3::sf_bytes(s.layoutSfC, s.sfRowsC, M / 2));
  } else {
    s.layoutSfB = p2m3::SfLayout::R8c4;
    s.sfRowsB = s.rowsBuf;
    s.bytesSfC = 0;
  }
  s.bytesSfB = static_cast<size_t>(p2m3::sf_bytes(s.layoutSfB, s.sfRowsB, K));
  return s;
}

// ---------------------------------------------------------------------------
// M3 numeric layer: build the operands from OUR quantizer and scale emitters.
//
// What the launch consumes when --quant emitted (the default):
//   A    all-0x11 bytes, i.e. every MXFP4 nibble is 1.0; the magnitudes come
//        from SfA, so the GEMM has a non-trivial but exactly known operand.
//   SfA  our R128c4 emitter over a synthetic linear [E*M, K/32] weight-scale
//        map (bytes 120..128, so weights land in [2^-7, 2]).
//   B    our block-32 quantizer over a deterministic bf16 [rowsB, K] tensor;
//        E4M3 bytes for GEMM1 (unpadded token rows) and GEMM2 (padded rows).
//   SfB  GEMM1 linear [T, K/32]; GEMM2 R8c4, both produced by the same
//        quantizer output run through sf_emit.
//   SfC  allocated as R8c4 over the padded tokens and pre-filled with a
//        sentinel: the kernel produces these scales, and the post-launch
//        coverage line reports how many cells it actually wrote.
//
// Every emitter result is compared against the independent reference emitter
// before it is uploaded, so a broken layout cannot reach the GPU silently.
// ---------------------------------------------------------------------------
uint64_t fnv1a64(void const* data, size_t bytes) {
  auto const* p = static_cast<uint8_t const*>(data);
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

// f32 -> bf16 bits, RNE (the engine's dg_expert_moe::f32_to_bf16_bits rule).
uint16_t bf16_bits_from_f32(float v) {
  uint32_t x = 0;
  std::memcpy(&x, &v, sizeof(x));
  if ((x & 0x7F800000u) == 0x7F800000u) {
    return static_cast<uint16_t>((x >> 16) | ((x & 0xFFFFu) ? 1u : 0u));
  }
  x = (x + 0x7FFFu + ((x >> 16) & 1u)) & 0xFFFF0000u;
  return static_cast<uint16_t>(x >> 16);
}

// Deterministic bf16 activation tensor: uniform in [-2, 2), no RNG state.
std::vector<uint16_t> make_activation_bf16(int64_t rows, int64_t cols, uint32_t salt) {
  std::vector<uint16_t> x(static_cast<size_t>(rows * cols));
  for (size_t i = 0; i < x.size(); ++i) {
    const uint32_t h = hash32(static_cast<uint32_t>(i) * 2654435761u ^ salt);
    const float v = static_cast<float>(static_cast<int32_t>(h % 8192u) - 4096) / 2048.0f;
    x[i] = bf16_bits_from_f32(v);
  }
  return x;
}

struct Emitted {
  std::vector<uint8_t> values;  // B: rowsB * K E4M3 bytes
  std::vector<uint8_t> sfB;
  std::vector<uint8_t> sfBLinear;  // [rowsB, K/32], before the layout emit
  std::vector<uint8_t> wSfLinear;  // [M, K/32] of one expert (all experts equal)
  std::vector<uint8_t> sfA;        // E * sf_bytes(R128c4, M, K)
  uint64_t fnvValues{0}, fnvSfB{0}, fnvSfA{0};
  int sfMin{0}, sfMax{0};
  int64_t zeroBlocks{0};
  bool sfARefOk{false}, sfBRefOk{true};
  bool contractOk{true};
  std::string contractDetail;
};

Emitted emitCase(CubinCase const& c, RoutingPlan const& p, bool gemm1, LaunchOpts const& o,
                 std::string const& tag) {
  Emitted e;
  CaseSizes const sz = caseSizes(c, p, gemm1);
  int64_t const M = c.n;
  int64_t const K = c.k;
  int64_t const nb = K / p2m3::kSfBlock;

  // --- weights: synthetic linear [M, K/32] per expert, emitted R128c4 -------
  std::vector<uint8_t> wlin(static_cast<size_t>(M * nb));
  for (int64_t i = 0; i < M; ++i) {
    for (int64_t j = 0; j < nb; ++j) {
      wlin[static_cast<size_t>(i * nb + j)] = static_cast<uint8_t>(120 + ((i * 7 + j * 13) % 9));
    }
  }
  e.wSfLinear = wlin;  // one expert's linear map, for the host C reference
  std::vector<uint8_t> const expertSf =
      p2m3::sf_emit(p2m3::SfLayout::R128c4, wlin.data(), M, K);
  std::vector<uint8_t> const expertRef =
      p2m3::sf_emit_reference(p2m3::SfLayout::R128c4, wlin.data(), M, K);
  e.sfARefOk = (expertSf == expertRef);
  e.sfA.resize(expertSf.size() * static_cast<size_t>(p.experts));
  for (int64_t g = 0; g < p.experts; ++g) {
    std::memcpy(e.sfA.data() + static_cast<size_t>(g) * expertSf.size(), expertSf.data(),
                expertSf.size());
  }
  e.fnvSfA = fnv1a64(e.sfA.data(), e.sfA.size());
  std::printf("  SF_EMIT %s buf=SfA layout=%s rows=%lld inner=%lld bytes=%zu fnv1a64=%016llx ref=%s\n",
              tag.c_str(), p2m3::sf_layout_name(p2m3::SfLayout::R128c4),
              static_cast<long long>(M * p.experts), static_cast<long long>(K), e.sfA.size(),
              static_cast<unsigned long long>(e.fnvSfA), e.sfARefOk ? "ok" : "MISMATCH");

  // --- activations: our block-32 quantizer, then the config's SF layout -----
  std::vector<uint16_t> const act = make_activation_bf16(sz.rowsB, K, gemm1 ? 1u : 2u);
  std::vector<uint8_t> q;
  std::vector<uint8_t> sfLin;
  p2m3::quantize_act_cpu(act.data(), sz.rowsB, K, p2m3::SfLayout::Linear, sz.rowsB, &q, &sfLin);
  e.sfMin = 255;
  e.sfMax = 0;
  for (uint8_t b : sfLin) {
    e.sfMin = std::min<int>(e.sfMin, b);
    e.sfMax = std::max<int>(e.sfMax, b);
    if (b == p2m3::kEngineZeroScaleByte) ++e.zeroBlocks;
  }
  e.sfBLinear = sfLin;
  if (sz.layoutSfB == p2m3::SfLayout::Linear) {
    e.sfB = sfLin;
  } else {
    e.sfB = p2m3::sf_emit(sz.layoutSfB, sfLin.data(), sz.sfRowsB, K);
    e.sfBRefOk = (e.sfB == p2m3::sf_emit_reference(sz.layoutSfB, sfLin.data(), sz.sfRowsB, K));
  }
  e.values = std::move(q);
  e.fnvValues = fnv1a64(e.values.data(), e.values.size());
  e.fnvSfB = fnv1a64(e.sfB.data(), e.sfB.size());
  std::printf(
      "  QUANT   %s rows=%lld cols=%lld q_bytes=%zu scale_bytes=%zu scale_byte=[%d..%d] "
      "zero_blocks=%lld\n",
      tag.c_str(), static_cast<long long>(sz.rowsB), static_cast<long long>(K), e.values.size(),
      sfLin.size(), e.sfMin, e.sfMax, static_cast<long long>(e.zeroBlocks));
  std::printf("  SF_EMIT %s buf=SfB layout=%s rows=%lld inner=%lld bytes=%zu fnv1a64=%016llx ref=%s\n",
              tag.c_str(), p2m3::sf_layout_name(sz.layoutSfB),
              static_cast<long long>(sz.sfRowsB), static_cast<long long>(K), e.sfB.size(),
              static_cast<unsigned long long>(e.fnvSfB), e.sfBRefOk ? "ok" : "MISMATCH");

  // --- the linear [T, K/32] contract, on the buffer GEMM1 will pass ---------
  if (gemm1) {
    p2m3::ActScaleBuffer const buf{e.sfB.data(), static_cast<int64_t>(e.sfB.size()),
                                   p2m3::SfBufferKind::Linear, nb};
    p2m3::ActScaleCheck const r = p2m3::check_activation_scale(p.numTokens, K, buf);
    e.contractOk = r.accepted();
    e.contractDetail = r.detail;
    std::printf("  CONTRACT %s hidden_states_scale vec_size=%lld -> %s (%s)\n", tag.c_str(),
                static_cast<long long>(r.vec_size), p2m3::act_scale_verdict_name(r.verdict),
                r.detail.c_str());
  }
  if (gemm1) {
    std::printf("  SF_ALLOC %s buf=SfC layout=%s rows=%lld inner=%lld bytes=%zu (written by the kernel)\n",
                tag.c_str(), p2m3::sf_layout_name(sz.layoutSfC),
                static_cast<long long>(sz.sfRowsC), static_cast<long long>(M / 2), sz.bytesSfC);
  }
  (void)o;
  return e;
}

// ---------------------------------------------------------------------------
// GEMM1 numeric golden check (constructive, host-side).
//
// The first device gate only counted nonzero C bytes, which cannot tell a
// correct fused epilogue from a wrong one. This computes the expected C for a
// few (padded row, 32-channel block) windows on the host and compares it with
// the bytes the kernel wrote:
//
//   A[m,k]   = 1.0 (MXFP4 nibble 0x11) * 2^(SfA[m, k/32] - 127)
//   B[t,k]   = qB[t,k] * 2^(SfB[t, k/32] - 127)
//   gate,up  = sum_k A[m,k] * B[tok,k]       (gate = channel m, up = channel m+M/2)
//   out      = clamp(up,+-10) * silu(min(gate,10))     alpha=1, beta=0
//   C code   = rn.satfinite(out / 2^(sfC-127))          with the KERNEL's sfC byte
//   sfC byte = floor(log2(amax_out)) + 119
//
// The last line is the kernel's own dq-scale convention, read out of the
// epilogue PTX: the C scale value is `2^floor(log2(amax)) * 2^-8` (the `and
// 0x7F800000` + `* 2^-8` pair) and its E8M0 byte is that value: floor+119,
// i.e. eight bits of headroom, which is why the top binade saturates at 448.
//
// Both gate/up pairings are evaluated and reported, so the pairing is resolved
// by the data instead of assumed. The kernel's own sfC byte is used as the
// value scale, which separates "is the arithmetic right" from "is the scale
// convention right".
// ---------------------------------------------------------------------------
struct Golden {
  int64_t total{0};
  int64_t exact[2] = {0, 0};      // [gate-first, up-first]
  int64_t within1[2] = {0, 0};
  int64_t sfTotal{0}, sfExact{0}, sfWithin1{0};
  int64_t rows{0}, realRows{0};
  int64_t activeCells{0}, activeNonZero{0};
  int maxAbsCode{0};
  // shift search: the kernel's codes at (row, block) against the reference of
  // (row+dr, block+dcb), to expose an indexing offset instead of guessing.
  int shiftDr{0}, shiftDcb{0};
  int64_t shiftBest{0}, shiftBase{0};
  int samples{0};
  bool ok{false};
  std::string detail;
};

// GEMM1 reference for one padded row, all M/2 output channels.
//   A[m,k] = e2m1_code_to_f32(1) * 2^(SfA-127) = 0.5 * 2^(SfA-127)
// (our weights are filled with 0x11, i.e. two E2M1 nibbles of code 1, and
// dg_expert_container.h:46 maps code 1 to 0.5, not 1.0 - the first version of
// this reference used 1.0 and was 2x the kernel's operand).
void gemm1RowRef(Emitted const& em, CubinCase const& c, int64_t tok, std::vector<double>* gate,
                 std::vector<double>* up) {
  const int64_t M = c.n, M2 = M / 2, K = c.k, nbK = K / p2m3::kSfBlock;
  constexpr double kA = 0.5;
  std::vector<double> b(K);
  for (int64_t k = 0; k < K; ++k) {
    const int64_t blk = k / p2m3::kSfBlock;
    b[static_cast<size_t>(k)] =
        p2m3::e4m3_to_f32_host(em.values[static_cast<size_t>(tok * K + k)]) *
        p2m3::e8m0_byte_to_scale(em.sfBLinear[static_cast<size_t>(tok * nbK + blk)]);
  }
  gate->assign(static_cast<size_t>(M2), 0.0);
  up->assign(static_cast<size_t>(M2), 0.0);
  for (int64_t m = 0; m < M2; ++m) {
    double g = 0.0, u = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      const int64_t blk = k / p2m3::kSfBlock;
      g += kA * p2m3::e8m0_byte_to_scale(em.wSfLinear[static_cast<size_t>(m * nbK + blk)]) *
           b[static_cast<size_t>(k)];
      u += kA * p2m3::e8m0_byte_to_scale(em.wSfLinear[static_cast<size_t>((m + M2) * nbK + blk)]) *
           b[static_cast<size_t>(k)];
    }
    (*gate)[static_cast<size_t>(m)] = g;
    (*up)[static_cast<size_t>(m)] = u;
  }
}

// GEMM1 reference for one 32-channel block of one padded row.
void gemm1BlockRef(Emitted const& em, CubinCase const& c, int64_t tok, int64_t cb, double* gate,
                   double* up) {
  const int64_t M = c.n, M2 = M / 2, K = c.k, nbK = K / p2m3::kSfBlock;
  constexpr double kA = 0.5;
  for (int i = 0; i < 32; ++i) {
    const int64_t m = cb * 32 + i;
    double g = 0.0, u = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      const int64_t blk = k / p2m3::kSfBlock;
      const double b = p2m3::e4m3_to_f32_host(em.values[static_cast<size_t>(tok * K + k)]) *
                       p2m3::e8m0_byte_to_scale(em.sfBLinear[static_cast<size_t>(tok * nbK + blk)]);
      g += kA * p2m3::e8m0_byte_to_scale(em.wSfLinear[static_cast<size_t>(m * nbK + blk)]) * b;
      u += kA * p2m3::e8m0_byte_to_scale(em.wSfLinear[static_cast<size_t>((m + M2) * nbK + blk)]) * b;
    }
    gate[i] = g;
    up[i] = u;
  }
}

double gemm1Act(double gate, double up) {
  const double g = std::fmin(gate, 10.0);
  const double u = std::fmin(std::fmax(up, -10.0), 10.0);
  return u * (g / (1.0 + std::exp(-g)));
}

// Full-row golden check over real padded rows: every one of the M/2 output
// channels of a row is compared, with the kernel's own per-block sfC byte as the
// value scale (so the scale convention is calibrated, not assumed).
Golden gemm1Golden(Emitted const& em, RoutingPlan const& p, CubinCase const& c, CaseSizes const& sz,
                   std::vector<uint8_t> const& cBytes, std::vector<uint8_t> const& sfBytes) {
  Golden g;
  const int64_t M = c.n, M2 = M / 2, nb = M2 / p2m3::kSfBlock;
  const int64_t rowsBuf = sz.rowsBuf;
  if (cBytes.size() < static_cast<size_t>(rowsBuf * M2) || sfBytes.empty() || em.sfBLinear.empty() ||
      em.wSfLinear.empty()) {
    g.detail = "inputs missing";
    return g;
  }
  for (int64_t r = 0; r < p.paddedTokens; ++r) {
    for (int64_t i = 0; i < M2; ++i) {
      const uint8_t b = cBytes[static_cast<size_t>(r * M2 + i)];
      if (b != 0) ++g.activeNonZero;
      const float dec = p2m3::e4m3_to_f32_host(b);
      if (std::isfinite(dec)) {
        g.maxAbsCode = std::max<int>(g.maxAbsCode, static_cast<int>(std::fabs(dec)));
      }
    }
  }
  g.activeCells = p.paddedTokens * M2;
  // Sample real (non-padding) rows spread over the padded layout, plus one
  // neighbour row on each side of the first for the row-shift search.
  std::vector<int64_t> rows;
  for (int64_t r = 0; r < p.paddedTokens && rows.size() < 4; r += std::max<int64_t>(1, p.paddedTokens / 4)) {
    if (p.realRow[static_cast<size_t>(r)]) rows.push_back(r);
  }
  if (rows.empty()) {
    g.detail = "no real rows";
    return g;
  }
  g.rows = static_cast<int64_t>(rows.size());
  g.realRows = 0;
  for (size_t ri = 0; ri < rows.size(); ++ri) {
    const int64_t pr = rows[ri];
    if (!p.realRow[static_cast<size_t>(pr)]) continue;
    ++g.realRows;
    const int64_t tok = p.routeMap[static_cast<size_t>(pr)];
    std::vector<double> gt, upv;
    gemm1RowRef(em, c, tok, &gt, &upv);
    std::vector<double> ref[2] = {std::vector<double>(static_cast<size_t>(M2)),
                                  std::vector<double>(static_cast<size_t>(M2))};
    for (int64_t m = 0; m < M2; ++m) {
      ref[0][static_cast<size_t>(m)] = gemm1Act(gt[static_cast<size_t>(m)], upv[static_cast<size_t>(m)]);
      ref[1][static_cast<size_t>(m)] = gemm1Act(upv[static_cast<size_t>(m)], gt[static_cast<size_t>(m)]);
    }
    for (int64_t cb = 0; cb < nb; ++cb) {
      const int64_t sfOff = p2m3::sf_offset(p2m3::SfLayout::R8c4, pr, cb, rowsBuf, M2);
      const int kb = static_cast<int>(sfBytes[static_cast<size_t>(sfOff)]);
      const double scale = kb == 0 ? 0.0 : p2m3::e8m0_byte_to_scale(kb);
      double amax = 0.0;
      for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(ref[0][static_cast<size_t>(cb * 32 + i)]));
      int refByte = 0;
      if (amax > 0.0) {
        int e2 = 0;
        std::frexp(amax, &e2);
        refByte = (e2 - 1) + 119;
        if (refByte < 0) refByte = 0;
        if (refByte > 254) refByte = 254;
      }
      ++g.sfTotal;
      if (refByte == kb) ++g.sfExact;
      if (std::abs(refByte - kb) <= 1) ++g.sfWithin1;
      for (int i = 0; i < 32; ++i) {
        const int64_t ch = cb * 32 + i;
        const int got = static_cast<int>(cBytes[static_cast<size_t>(pr * M2 + ch)]);
        ++g.total;
        for (int pr_i = 0; pr_i < 2; ++pr_i) {
          const int want = scale > 0.0
                               ? static_cast<int>(p2m3::e4m3_from_f32(
                                     static_cast<float>(ref[pr_i][static_cast<size_t>(ch)] / scale)))
                               : 0;
          if (want == got) ++g.exact[pr_i];
          if (std::abs(want - got) <= 1) ++g.within1[pr_i];
          if (pr_i == 1 && want != got && g.samples < 6) {
            std::printf("  GOLDEN_SAMPLE row=%lld block=%lld ch=%lld got=0x%02x gate_first=0x%02x "
                        "up_first=0x%02x sf=%d ref=%.6g gate=%.6g up=%.6g\n",
                        static_cast<long long>(pr), static_cast<long long>(cb),
                        static_cast<long long>(ch), got,
                        static_cast<int>(p2m3::e4m3_from_f32(
                            static_cast<float>(ref[0][static_cast<size_t>(ch)] / scale))),
                        want, kb, ref[1][static_cast<size_t>(ch)], gt[static_cast<size_t>(ch)],
                        upv[static_cast<size_t>(ch)]);
            ++g.samples;
          }
        }
      }
    }
  }
  // Row/block shift search on the first sampled row: if an indexing offset is
  // the problem, this prints where the reference does match.
  if (g.realRows > 0 && g.total > 0) {
    const int64_t pr0 = rows[0];
    g.shiftBase = 0;
    g.shiftBest = -1;
    for (int64_t cand_pr = std::max<int64_t>(0, pr0 - 1);
         cand_pr <= std::min<int64_t>(p.paddedTokens - 1, pr0 + 1); ++cand_pr) {
      if (!p.realRow[static_cast<size_t>(cand_pr)]) continue;
      std::vector<double> gt, upv;
      gemm1RowRef(em, c, p.routeMap[static_cast<size_t>(cand_pr)], &gt, &upv);
      for (int dcb = -1; dcb <= 1; ++dcb) {
        int64_t match = 0, n = 0;
        for (int64_t cb = std::max<int64_t>(0, -dcb); cb < std::min(nb, nb - dcb); ++cb) {
          const int kb = static_cast<int>(
              sfBytes[static_cast<size_t>(p2m3::sf_offset(p2m3::SfLayout::R8c4, pr0, cb, rowsBuf, M2))]);
          const double scale = kb == 0 ? 0.0 : p2m3::e8m0_byte_to_scale(kb);
          for (int i = 0; i < 32; ++i) {
            const int64_t ch = cb * 32 + i;
            const int got = static_cast<int>(cBytes[static_cast<size_t>(pr0 * M2 + ch)]);
            const int want = scale > 0.0
                                 ? static_cast<int>(p2m3::e4m3_from_f32(static_cast<float>(
                                       gemm1Act(gt[static_cast<size_t>((cb + dcb) * 32 + i)],
                                                upv[static_cast<size_t>((cb + dcb) * 32 + i)]) /
                                       scale)))
                                 : 0;
            if (want == got) ++match;
            ++n;
          }
        }
        if (cand_pr == pr0 && dcb == 0) g.shiftBase = match;
        if (match > g.shiftBest) {
          g.shiftBest = match;
          g.shiftDr = static_cast<int>(cand_pr - pr0);
          g.shiftDcb = static_cast<int>(dcb);
        }
        std::printf("  GOLDEN_SHIFT row%+lld block%+lld matches=%lld/%lld\n",
                    static_cast<long long>(cand_pr - pr0), static_cast<long long>(dcb),
                    static_cast<long long>(match), static_cast<long long>(n));
      }
    }
  }
  // Row/block search for the first sampled row: which token row and which block
  // do the kernel's bytes actually come from? This separates "the B gather reads
  // a different row" from "the block mapping is shifted" from "the values are
  // wrong" in a single run. Block 0 of the row, 32 codes per candidate.
  if (g.realRows > 0 && g.total > 0) {
    const int64_t pr0 = rows[0];
    const int kb0 = static_cast<int>(
        sfBytes[static_cast<size_t>(p2m3::sf_offset(p2m3::SfLayout::R8c4, pr0, 0, rowsBuf, M2))]);
    const double scale0 = kb0 == 0 ? 0.0 : p2m3::e8m0_byte_to_scale(kb0);
    int64_t bestTok = -1, bestTokMatch = -1, routeMatch = -1;
    for (int64_t t = 0; t < p.numTokens; ++t) {
      double gt[32], upv[32];
      gemm1BlockRef(em, c, t, 0, gt, upv);
      int64_t match = 0;
      for (int i = 0; i < 32; ++i) {
        const int got = static_cast<int>(cBytes[static_cast<size_t>(pr0 * M2 + i)]);
        const int want = scale0 > 0.0 ? static_cast<int>(p2m3::e4m3_from_f32(
                                            static_cast<float>(gemm1Act(gt[i], upv[i]) / scale0)))
                                      : 0;
        if (want == got) ++match;
      }
      if (t == p.routeMap[static_cast<size_t>(pr0)]) routeMatch = match;
      if (match > bestTokMatch) {
        bestTokMatch = match;
        bestTok = t;
      }
    }
    std::printf("  GOLDEN_ROWSEARCH row=%lld block=0 routeMap=%lld route_matches=%lld/32 "
                "best_token=%lld matches=%lld/32\n",
                static_cast<long long>(pr0),
                static_cast<long long>(p.routeMap[static_cast<size_t>(pr0)]),
                static_cast<long long>(routeMatch < 0 ? -1 : routeMatch),
                static_cast<long long>(bestTok), static_cast<long long>(bestTokMatch));
    // Per-block match sweep for the same row with the routeMap token.
    std::printf("  GOLDEN_BLOCKS row=%lld matches[0..9]=[", static_cast<long long>(pr0));
    int64_t blocksOk = 0;
    double gt[32], upv[32];
    for (int64_t cb = 0; cb < nb; ++cb) {
      gemm1BlockRef(em, c, p.routeMap[static_cast<size_t>(pr0)], cb, gt, upv);
      const int kb = static_cast<int>(
          sfBytes[static_cast<size_t>(p2m3::sf_offset(p2m3::SfLayout::R8c4, pr0, cb, rowsBuf, M2))]);
      const double scale = kb == 0 ? 0.0 : p2m3::e8m0_byte_to_scale(kb);
      int64_t match = 0;
      for (int i = 0; i < 32; ++i) {
        const int got = static_cast<int>(cBytes[static_cast<size_t>(pr0 * M2 + cb * 32 + i)]);
        const int want = scale > 0.0 ? static_cast<int>(p2m3::e4m3_from_f32(
                                          static_cast<float>(gemm1Act(gt[i], upv[i]) / scale)))
                                     : 0;
        if (want == got) ++match;
      }
      if (cb < 10) std::printf("%s%lld", cb ? " " : "", static_cast<long long>(match));
      if (match == 32) ++blocksOk;
      if (cb == 0) {
        std::printf("] first_block: sf=%d gate[0..2]=(%.5g %.5g %.5g) up[0..2]=(%.5g %.5g %.5g) "
                    "out0=%.5g code_want=%d\n",
                    kb, gt[0], gt[1], gt[2], upv[0], upv[1], upv[2], gemm1Act(gt[0], upv[0]),
                    scale > 0.0 ? static_cast<int>(p2m3::e4m3_from_f32(
                                      static_cast<float>(gemm1Act(gt[0], upv[0]) / scale)))
                                : 0);
        std::printf("  GOLDEN_BLOCKS row=%lld blocks_full_match=%lld/%lld",
                    static_cast<long long>(pr0), static_cast<long long>(blocksOk),
                    static_cast<long long>(nb));
      }
    }
    std::printf("\n");
  }
  g.ok = true;
  char buf[256];
  std::snprintf(buf, sizeof(buf), "rows=%lld real=%lld codes=%lld blocks=%lld",
                static_cast<long long>(g.rows), static_cast<long long>(g.realRows),
                static_cast<long long>(g.total), static_cast<long long>(g.sfTotal));
  g.detail = buf;
  return g;
}

// ---------------------------------------------------------------------------
// --dry-run
// ---------------------------------------------------------------------------
int dryRun(LaunchOpts const& opts) {
  std::printf("== 0. M3 numeric layer (CPU-only: quantizer twin, layouts, contract) ==\n");
  {
    int numericChecks = 0;
    int const numericFails = p2m3::selfcheck_numeric(stdout, &numericChecks);
    if (numericFails != 0) g_failures += numericFails;
  }
  std::printf("\n== 1. parameter block ABI (vendored headers + host cuda.h, no GPU) ==\n");
  using KP = ::batchedGemm::KernelParams;
  // The kernel parameter block is the C++ object the launcher fills and hands to
  // cuLaunchKernelEx. Its size is NOT sizeof(): the driver copies exactly the
  // byte count the *cubin* declares, so the invariant is
  //   roundUp(fieldSpan, cubinParamAlign) == cubinParamBytes
  // where fieldSpan is the end of the last declared member. sizeof() may be
  // larger purely because CUtensorMap's alignas() differs between CUDA
  // toolkits (64 B in cuda.h 12.x, 128 B in cuda.h 13.0) -- that is trailing
  // padding the kernel never reads, but it must not be mistaken for a layout
  // change, and it must never hide one.
  constexpr size_t kFieldSpan =
    offsetof(KP, ptrDynamicTileCounter) + sizeof(KP::ptrDynamicTileCounter);
  constexpr size_t kTailPadding = sizeof(KP) - kFieldSpan;
  std::printf("  sizeof(KernelParams) = %zu B, alignof = %zu B (CUtensorMap %zu B / align %zu)\n",
              sizeof(KP), alignof(KP), sizeof(CUtensorMap), alignof(CUtensorMap));
  std::printf("  field span (end of last member) = %zu B; host tail padding = %zu B\n", kFieldSpan,
              kTailPadding);
  check(sizeof(KP) <= 32 * 1024, "host struct still fits the 32 KiB kernel parameter limit");
  check(kTailPadding < alignof(KP), "host sizeof - field span is tail padding only",
        fmt("(%zu < %zu)", kTailPadding, alignof(KP)));

  // Pinned field offsets. The cubin only tells us the total byte count, so this
  // table is what catches a field being inserted, removed or resized in the
  // middle of the struct. Values are the layout that matches the shipped cubins
  // (validated by the per-cubin size/alignment check below).
  struct Field {
    char const* name;
    size_t got;
    size_t want;
  } const fields[] = {
      {"tmaA", offsetof(KP, tmaA), 0},
      {"tmaB", offsetof(KP, tmaB), 128},
      {"tmaC", offsetof(KP, tmaC), 256},
      {"tmaSfA", offsetof(KP, tmaSfA), 384},
      {"tmaSfB", offsetof(KP, tmaSfB), 512},
      {"ptrA", offsetof(KP, ptrA), 768},
      {"strideInBytesA", offsetof(KP, strideInBytesA), 776},
      {"ptrB", offsetof(KP, ptrB), 784},
      {"ptrC", offsetof(KP, ptrC), 800},
      {"permutedIdxToExpandedIdx", offsetof(KP, permutedIdxToExpandedIdx), 808},
      {"expertWeightsPtr", offsetof(KP, expertWeightsPtr), 816},
      {"ptrScaleC", offsetof(KP, ptrScaleC), 824},
      {"ptrScaleAct", offsetof(KP, ptrScaleAct), 832},
      {"ptrScaleGate", offsetof(KP, ptrScaleGate), 840},
      {"ptrClampLimit", offsetof(KP, ptrClampLimit), 848},
      {"ptrGatedActAlpha", offsetof(KP, ptrGatedActAlpha), 856},
      {"ptrGatedActBeta", offsetof(KP, ptrGatedActBeta), 864},
      {"k", offsetof(KP, k), 872},
      {"nm", offsetof(KP, nm), 876},
      {"tileStridePerBatch", offsetof(KP, tileStridePerBatch), 880},
      {"ptrDqSfsC", offsetof(KP, ptrDqSfsC), 888},
      {"ptrSfA", offsetof(KP, ptrSfA), 896},
      {"ptrSfB", offsetof(KP, ptrSfB), 904},
      {"ptrPerTokenSfA", offsetof(KP, ptrPerTokenSfA), 912},
      {"ptrPerTokenSfB", offsetof(KP, ptrPerTokenSfB), 920},
      {"ptrBias", offsetof(KP, ptrBias), 928},
      {"ptrPermutedIdxToBiasRowIdx", offsetof(KP, ptrPermutedIdxToBiasRowIdx), 936},
      {"ptrSfC", offsetof(KP, ptrSfC), 944},
      {"ptrRouteMap", offsetof(KP, ptrRouteMap), 952},
      {"numTokens", offsetof(KP, numTokens), 960},
      {"numBatches", offsetof(KP, numBatches), 964},
      {"ptrNumNonExitingCtas", offsetof(KP, ptrNumNonExitingCtas), 968},
      {"ptrTotalNumPaddedTokens", offsetof(KP, ptrTotalNumPaddedTokens), 976},
      {"ptrCtaIdxXyToBatchIdx", offsetof(KP, ptrCtaIdxXyToBatchIdx), 984},
      {"ptrCtaIdxXyToMnLimit", offsetof(KP, ptrCtaIdxXyToMnLimit), 992},
      {"totalNumPaddedTokens", offsetof(KP, totalNumPaddedTokens), 1000},
      {"totalNumOutputPaddedTokens", offsetof(KP, totalNumOutputPaddedTokens), 1004},
      {"ctaIdxXyToBatchIdx", offsetof(KP, ctaIdxXyToBatchIdx), 1008},
      {"ctaIdxXyToMnLimit", offsetof(KP, ctaIdxXyToMnLimit), 9200},
      {"ctasInTokenDimPerBatch", offsetof(KP, ctasInTokenDimPerBatch), 17392},
      {"batchStrideInCtas", offsetof(KP, batchStrideInCtas), 17396},
      {"rank", offsetof(KP, rank), 17400},
      {"tpGrpSize", offsetof(KP, tpGrpSize), 17404},
      {"ptrMulticastCompletionBarUc", offsetof(KP, ptrMulticastCompletionBarUc), 17408},
      {"ptrMulticastCompletionBarMc", offsetof(KP, ptrMulticastCompletionBarMc), 17416},
      {"ptrPartialRowMax", offsetof(KP, ptrPartialRowMax), 17424},
      {"ptrRowMaxCompletionBars", offsetof(KP, ptrRowMaxCompletionBars), 17432},
      {"ptrDynamicTileCounter", offsetof(KP, ptrDynamicTileCounter), 17440},
  };
  int badOffsets = 0;
  for (auto const& f : fields) {
    if (f.got != f.want) {
      std::printf("  [FAIL] offset %s = %zu, pinned %zu\n", f.name, f.got, f.want);
      ++badOffsets;
    }
  }
  check(badOffsets == 0, "pinned field offsets unchanged",
        fmt("(%zu fields, %d bad)", sizeof(fields) / sizeof(fields[0]), badOffsets));

  auto bmm = btg::BatchedGemmInterface();
  std::printf("  manifest: %zu batched-GEMM configs (vendored flashinferMetaInfo.h)\n",
              bmm.getNumBatchedGemmConfigs());
  check(bmm.getNumBatchedGemmConfigs() == 3418, "manifest length is the pinned 3418");

  int launched = 0;
  for (size_t ci = 0; ci < sizeof(kCases) / sizeof(kCases[0]); ++ci) {
    auto const& c = kCases[ci];
    std::printf("\n== 2. %s ==\n", c.label);
    std::string path = rootDir() + "/" + kArtifactPrefix + c.fileName;
    std::string bytes;
    bool got = readFile(path, &bytes);
    check(got, "cubin present and readable", path);
    if (!got) continue;

    PtxKernel pk;
    bool ptx = extractPtxKernel(bytes, &pk);
    check(ptx, "embedded PTX found (.nv_debug_ptx_txt)");
    std::printf("  target=%s entries=%zu maxntid=%s\n", pk.target.c_str(), pk.entries.size(),
                pk.maxntid.c_str());
    for (auto const& e : pk.entries) std::printf("  .entry %s\n", e.c_str());
    std::printf("  PTX param block: %s[%zu] align %zu\n", pk.paramName.c_str(), pk.paramBytes,
                pk.paramAlign);
    if (pk.paramAlign == 0) pk.paramAlign = 1;  // defensive: PTX always declares one
    size_t const paddedSpan = (kFieldSpan + pk.paramAlign - 1) / pk.paramAlign * pk.paramAlign;
    check(paddedSpan == pk.paramBytes,
          "cubin param block == field span rounded to the kernel's declared alignment",
          fmt("(%zu vs %zu; span %zu, kernel align %zu)", pk.paramBytes, paddedSpan, kFieldSpan,
              pk.paramAlign));
    check(pk.paramAlign <= alignof(KP), "host struct alignment is at least the kernel's",
          fmt("(%zu <= %zu)", pk.paramAlign, alignof(KP)));
    std::printf("  host view: sizeof=%zu B, span=%zu B, padded-to-kernel-align=%zu B\n", sizeof(KP),
                kFieldSpan, paddedSpan);

    // Config selection: exactly what loadCubinData() would resolve.
    std::string fn = functionNameOf(c.fileName);
    int32_t idx = -1;
    auto const* cfgs = bmm.getBatchedGemmConfigs();
    for (size_t i = 0; i < bmm.getNumBatchedGemmConfigs(); ++i) {
      if (cfgs[i].mFunctionName != nullptr && fn == cfgs[i].mFunctionName) {
        idx = static_cast<int32_t>(i);
        break;
      }
    }
    check(idx >= 0, "config with this function name exists in the manifest", fn);
    if (idx < 0) continue;
    auto const& cfg = cfgs[idx];
    auto const& o = cfg.mOptions;
    std::printf("  config[%d] arch=%s threads/CTA=%u smem=%u B tile=%dx%dx%d cluster=%dx%dx%d\n",
                idx, archName(cfg.mSm), cfg.mNumThreadsPerCTA, cfg.mSharedMemSize, o.mTileM,
                o.mTileN, o.mTileK, o.mClusterDimX, o.mClusterDimY, o.mClusterDimZ);
    std::printf("  dtype A=%s B=%s C=%s fusedAct=%d eltwiseAct=%d staticBatch=%d routeImpl=%d\n",
                tgen::dtypeToString(o.mDtypeA).c_str(), tgen::dtypeToString(o.mDtypeB).c_str(),
                tgen::dtypeToString(o.mDtypeC).c_str(), static_cast<int>(o.mFusedAct),
                static_cast<int>(o.mEltwiseActType), static_cast<int>(o.mIsStaticBatch),
                static_cast<int>(o.mRouteImpl));
    std::printf("  sfLayout A=%s B=%s C=%s blockA=%d blockB=%d routeSfsImpl=%d\n",
                tgen::sfLayoutToString(o.mSfLayoutA).c_str(),
                tgen::sfLayoutToString(o.mSfLayoutB).c_str(),
                tgen::sfLayoutToString(o.mSfLayoutC).c_str(), o.mSfBlockSizeA, o.mSfBlockSizeB,
                o.mRouteSfsImpl.has_value() ? static_cast<int>(*o.mRouteSfsImpl) : -1);
    check(pk.maxntid.find(std::to_string(cfg.mNumThreadsPerCTA)) != std::string::npos,
          "PTX .maxntid agrees with manifest mNumThreadsPerCTA", pk.maxntid);

    // Routing plan for this shape: the same builder --launch uses. numTokens is
    // the *token* count (the routed pair count is numTokens * top_k).
    RoutingPlan const plan = makePlan(opts, o.mTileN);
    printPlan(plan, opts);
    checkPlan(plan);
    CaseSizes const sz = caseSizes(c, plan, ci == 0);
    std::printf("  buffers: A=%zu SfA=%zu B=%zu SfB=%zu C=%zu SfC=%zu\n", sz.bytesA, sz.bytesSfA,
                sz.bytesB, sz.bytesSfB, sz.bytesC, sz.bytesSfC);
    if (ci == 0) {
      // The SfC coverage contract, computed from the plan (no GPU): the kernel
      // writes one E8M0 byte per (real padded row, 32-channel block) and nothing
      // for the padding rows inside an expert's last 8-row tile.
      int64_t const blocksPerRow = c.n / 2 / 32;
      int64_t realRows = 0;
      for (uint8_t v : plan.realRow) realRows += v;
      std::printf("  SF_EXPECT_PLAN %s pairs=%d blocks_per_row=%lld bytes=%lld groups=%lld "
                  "real_rows=%lld\n",
                  c.label, plan.pairs, static_cast<long long>(blocksPerRow),
                  static_cast<long long>(plan.pairs * blocksPerRow),
                  static_cast<long long>(plan.numNonExitingCtas),
                  static_cast<long long>(realRows));
      std::printf("  SF_EXPECT_PLAN %s group_real_rows[0..9]=[", c.label);
      for (int32_t g = 0; g < 10 && g < plan.numNonExitingCtas; ++g) {
        int32_t n = 0;
        for (int32_t i = 0; i < plan.tileN; ++i) {
          n += plan.realRow[static_cast<size_t>(g * plan.tileN + i)];
        }
        std::printf("%s%d", g ? " " : "", n);
      }
      std::printf("] padding_rows=%lld\n",
                  static_cast<long long>(plan.bufTokens - realRows));
    }
    std::printf("  scale buffers: SfA=%s (%lldx%lld) SfB=%s (%lldx%lld) SfC=%s\n",
                p2m3::sf_layout_name(p2m3::SfLayout::R128c4),
                static_cast<long long>(plan.experts * c.n), static_cast<long long>(c.k),
                p2m3::sf_layout_name(sz.layoutSfB), static_cast<long long>(sz.sfRowsB),
                static_cast<long long>(c.k), p2m3::sf_layout_name(sz.layoutSfC));
    if (opts.emittedScales) {
      // The same emission the launch performs, so --dry-run gates the numeric
      // wiring (emitter == reference, contract accepted, sizes exact) with no GPU.
      Emitted const em = emitCase(c, plan, ci == 0, opts, c.label);
      check(em.sfARefOk, "SfA emit == reference (R128c4)");
      check(em.sfBRefOk, "SfB emit == reference");
      if (ci == 0) {
        check(em.contractOk, "linear [T, K/32] contract accepts our SfB", em.contractDetail);
      }
      check(em.values.size() == sz.bytesB && em.sfB.size() == sz.bytesSfB &&
                em.sfA.size() == sz.bytesSfA,
            "emitted buffer sizes match the device sizes");
    } else {
      std::printf("  [note] --quant synthetic: buffers stay zero-filled (M2 control)\n");
    }

    // Grid/block/cluster for our shape, exactly as run() computes it
    // (BatchedGemmInterface.h:646-647, 740-742, 798-807). For batchN the token
    // dim is grid.y, so grid.y == mMaxNumCtasInTokenDim.
    btg::BatchedGemmData data{};
    data.mProblemDimensions.mNumBatches = opts.experts;
    data.mProblemDimensions.mNumTokens = opts.numTokens;
    data.mProblemDimensions.mBatchM = false;  // transposeMmaOutput
    data.mProblemDimensions.mBatchedN = std::vector<int32_t>{};
    data.mProblemDimensions.mM = c.n;
    data.mProblemDimensions.mN = opts.numTokens;
    data.mProblemDimensions.mK = c.k;
    data.mProblemDimensions.mValidM = c.n;
    data.mProblemDimensions.mValidN = opts.numTokens;
    data.mProblemDimensions.mValidK = c.k;
    data.mProblemDimensions.mMaxNumCtasInTokenDim = plan.maxCtas;
    auto constOpts = bmm.getOptionsFromConfigAndData(cfg, data);
    std::vector<int32_t> grid;
    size_t ws = 0;
    bool valid = false;
    try {
      grid = bmm.getLaunchGrid(constOpts, data.mProblemDimensions.mMaxNumCtasInTokenDim, 148);
      ws = bmm.getWorkspaceSizeInBytes(cfg, data);
      valid = bmm.isValidConfig(cfg, data);
    } catch (std::exception const& e) {
      check(false, "grid/workspace/config check threw", e.what());
      continue;
    }
    std::printf("  GemmMNK=%d %d %d numBatches=%d -> grid=(%d,%d,%d) block=(%u,1,1) cluster=(%d,%d,%d)"
                " smem=%u B workspace=%zu B validConfig=%d\n",
                c.m, c.n, c.k, opts.experts, grid[0], grid[1], grid.size() > 2 ? grid[2] : 1,
                cfg.mNumThreadsPerCTA, o.mClusterDimX, o.mClusterDimY, o.mClusterDimZ,
                cfg.mSharedMemSize, ws, static_cast<int>(valid));
    check(grid.size() >= 2 && grid[0] == divUp(c.n, o.mTileM) && grid[1] == plan.maxCtas,
          "grid is (M tiles, token-dim CTAs) for the transposed GEMM",
          fmt("(%d,%d) vs (%d,%d)", grid.size() > 0 ? grid[0] : -1, grid.size() > 1 ? grid[1] : -1,
              divUp(c.n, o.mTileM), plan.maxCtas));
    check(valid, "config accepts our (numBatches, M, N, K)");
    check(cfg.mSharedMemSize <= 227 * 1024, "dynamic smem within the sm100 per-CTA budget");
    ++launched;
  }
  std::printf("\n--dry-run: %d case(s) checked, %d failure(s)\n", launched, g_failures);
  return g_failures == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------
// --load : the driver-API half. Same three calls the vendored launcher makes
// (BatchedGemmInterface.h:788-789).
// ---------------------------------------------------------------------------
const char* cuStr(CUresult r) {
  const char* s = nullptr;
  cuGetErrorName(r, &s);
  return s ? s : "?";
}

int gpuLoad() {
  CUresult r = cuInit(0);
  if (r != CUDA_SUCCESS) return std::printf("cuInit: %s\n", cuStr(r)), 1;
  int dev = 0;
  CUdevice cd;
  cuDeviceGet(&cd, dev);
  char name[128] = {0};
  cuDeviceGetName(name, sizeof(name), cd);
  int cc = 0, sm = 0;
  cuDeviceGetAttribute(&cc, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cd);
  cuDeviceGetAttribute(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cd);
  std::printf("== device %d: %s sm_%d SMs=%d ==\n", dev, name, cc * 10, sm);
  CUcontext ctx;
  // CUDA 13 renamed cuCtxCreate to cuCtxCreate_v4 (extra CUctxCreateParams).
  // The primary context is what an inference engine actually runs in, and it
  // needs no params struct, so retain that instead.
  if (cuDevicePrimaryCtxRetain(&ctx, cd) != CUDA_SUCCESS) {
    std::fprintf(stderr, "cuDevicePrimaryCtxRetain failed\n");
    return 2;
  }
  // Retaining the primary context does not make it current; every cu* call
  // below (cuModuleLoadData, cuModuleGetFunction, cuFuncGetAttribute) and the
  // cudaMalloc/cudaMemcpy ones in --launch need it current.
  if (cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
    std::fprintf(stderr, "cuCtxSetCurrent failed\n");
    return 2;
  }

  for (auto const& c : kCases) {
    std::string bytes;
    if (!readFile(rootDir() + "/" + kArtifactPrefix + c.fileName, &bytes)) {
      std::printf("  [FAIL] missing %s\n", c.fileName);
      ++g_failures;
      continue;
    }
    CUmodule mod = nullptr;
    r = cuModuleLoadData(&mod, bytes.data());
    check(r == CUDA_SUCCESS, "cuModuleLoadData", cuStr(r));
    if (r != CUDA_SUCCESS) continue;
    CUfunction fn = nullptr;
    std::string fname = functionNameOf(c.fileName);
    r = cuModuleGetFunction(&fn, mod, fname.c_str());
    check(r == CUDA_SUCCESS, "cuModuleGetFunction", fname);
    if (r != CUDA_SUCCESS) continue;
    int nregs = 0, maxthr = 0, smem = 0, dsmem = 0, lmem = 0, bver = 0, pver = 0;
    cuFuncGetAttribute(&nregs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
    cuFuncGetAttribute(&maxthr, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn);
    cuFuncGetAttribute(&smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
    cuFuncGetAttribute(&dsmem, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn);
    cuFuncGetAttribute(&lmem, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
    cuFuncGetAttribute(&bver, CU_FUNC_ATTRIBUTE_BINARY_VERSION, fn);
    cuFuncGetAttribute(&pver, CU_FUNC_ATTRIBUTE_PTX_VERSION, fn);
    std::printf(
        "  %s\n    regs=%d maxThreads=%d staticSmem=%d maxDynamicSmem=%d local=%d bin=%d ptx=%d\n",
        c.label, nregs, maxthr, smem, dsmem, lmem, bver, pver);
    // The launcher grants the cubin's dynamic smem ceiling per launch
    // (CudaKernelLauncher.h:133-150). Prove the driver accepts it, which is the
    // R4 risk ("221 KiB per CTA") without needing a launch.
    auto const* cfgsL = batchedGemm::batchedGemm::BatchedGemmInterface().getBatchedGemmConfigs();
    uint32_t wantSmem = 0;
    for (size_t i = 0; i < batchedGemm::batchedGemm::BatchedGemmInterface().getNumBatchedGemmConfigs();
         ++i) {
      if (cfgsL[i].mFunctionName != nullptr && fname == cfgsL[i].mFunctionName) {
        wantSmem = cfgsL[i].mSharedMemSize;
        break;
      }
    }
    CUresult rs = cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                    static_cast<int>(wantSmem));
    check(rs == CUDA_SUCCESS, "cuFuncSetAttribute grants the manifest dynamic smem",
          fmt("(%u B: %s)", wantSmem, cuStr(rs)));
    cuModuleUnload(mod);
  }
  // The primary context is retained, not created: it must be released, not
  // destroyed (cuCtxDestroy on a primary context returns CUDA_ERROR_INVALID_CONTEXT,
  // which compute-sanitizer counts as an API error even when the kernel is clean).
  cuDevicePrimaryCtxRelease(cd);
  std::printf("--load: %d failure(s)\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}

// ---------------------------------------------------------------------------
// --launch : the whole route-(B) call for GEMM1 and GEMM2 at the short-cell
// shape. Proves the ABI is drivable end to end; numerics come later (M3) once
// the scale-layout conversion exists.
//
// The routing contract implemented here (see makeRealPlan and the M3 report):
//   mMaxNumCtasInTokenDim   = getMaxNumCtasInBatchDim(tokens, topK, experts, tileN)
//   routeMap[row]           = token row in the unpadded activation matrix
//   ctaIdxXyToBatchIdx[c]   = expert of token-dim CTA c
//   ctaIdxXyToMnLimit[c]    = min(expandedIdx_e + (i+1)*tileN, expandedIdx_e + N_e)
//   ptrNumNonExitingCtas    = paddedTokens / tileN
//   ptrTotalNumPaddedTokens = sum_e divUpMul(N_e, tileN)
//   clampLimit/alpha/beta   = one float PER EXPERT (the fused gated-act epilogue
//                             indexes them with ctaIdxXyToBatchIdx[cta])
// ---------------------------------------------------------------------------
struct DevBuf {
  std::string name;
  void* p{nullptr};
  size_t bytes{0};
};

DevBuf devBuf(std::string const& name, size_t bytes) {
  DevBuf b;
  b.name = name;
  b.bytes = bytes;
  void* p = nullptr;
  cudaError_t rc = cudaMalloc(&p, bytes ? bytes : 4);
  if (rc != cudaSuccess) {
    std::printf("BUF name=%s base=0x0 bytes=%zu alloc=FAILED(%s)\n", name.c_str(), bytes,
                cudaGetErrorName(rc));
    return b;
  }
  b.p = p;
  cudaMemset(p, 0, bytes ? bytes : 4);
  std::printf("BUF name=%s base=0x%llx bytes=%zu\n", name.c_str(),
              static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p)), bytes);
  return b;
}

void upload(DevBuf const& b, void const* src, size_t bytes) {
  if (b.p != nullptr && bytes > 0) cudaMemcpy(b.p, src, bytes, cudaMemcpyHostToDevice);
}

void fillFloats(DevBuf const& b, float v, size_t n) {
  if (b.p == nullptr || n == 0) return;
  std::vector<float> h(n, v);
  cudaMemcpy(b.p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
}

int32_t tileNOf(CubinCase const& c) {
  auto bmm = btg::BatchedGemmInterface();
  std::string fn = functionNameOf(c.fileName);
  auto const* cfgs = bmm.getBatchedGemmConfigs();
  for (size_t i = 0; i < bmm.getNumBatchedGemmConfigs(); ++i) {
    if (cfgs[i].mFunctionName != nullptr && fn == cfgs[i].mFunctionName) return cfgs[i].mOptions.mTileN;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Post-launch numeric scan. The one-layer numeric parity is the next round; the
// only claim here is "the kernel consumed our buffers and produced a finite,
// non-degenerate output", plus (GEMM1) how much of the R8c4 SfC the kernel
// actually wrote, read back through the sentinel.
// ---------------------------------------------------------------------------
struct CStats {
  int64_t n{0}, nonFinite{0}, nonZero{0};
  float min{0.0f}, max{0.0f};
  double mean{0.0};
  bool ok{false};
};

CStats statsOf(std::vector<uint8_t> const& h, bool bf16) {
  CStats s;
  if (h.empty()) return s;
  const int64_t nElems = static_cast<int64_t>(h.size() / (bf16 ? 2 : 1));
  double sum = 0.0;
  s.min = 3.4e38f;
  s.max = -3.4e38f;
  for (int64_t i = 0; i < nElems; ++i) {
    float v;
    if (bf16) {
      v = p2m3::bf16_bits_to_f32(reinterpret_cast<uint16_t const*>(h.data())[i]);
    } else {
      v = p2m3::e4m3_to_f32_host(h[static_cast<size_t>(i)]);
    }
    ++s.n;
    if (!std::isfinite(v)) {
      ++s.nonFinite;
      continue;
    }
    if (v != 0.0f) ++s.nonZero;
    s.min = std::min(s.min, v);
    s.max = std::max(s.max, v);
    sum += v;
  }
  s.mean = s.n > 0 ? sum / static_cast<double>(s.n) : 0.0;
  s.ok = true;
  return s;
}

CStats scanC(DevBuf const& b, int64_t nElems, bool bf16) {
  CStats s;
  if (b.p == nullptr || nElems <= 0) return s;
  std::vector<uint8_t> h(static_cast<size_t>(nElems) * (bf16 ? 2 : 1), 0);
  if (cudaMemcpy(h.data(), b.p, h.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return s;
  return statsOf(h, bf16);
}

// Coverage of a scale-factor buffer the kernel writes: which R8c4 row-groups it
// touched, and the byte range it wrote. The 608-row R8c4 layout at 64 tokens is
// 76 groups of 512 B; a group is "written" when any of its bytes differs from
// the pre-fill sentinel.
struct SfCoverage {
  int64_t bytes{0}, written{0};
  int64_t groups{0}, groupsWritten{0};
  uint64_t bitmap[5] = {0, 0, 0, 0, 0};  // up to 320 R8c4 row-groups
  int minByte{256}, maxByte{-1};
  int64_t groupBytesWrittenMin{-1}, groupBytesWrittenMax{-1};
};

SfCoverage sfCoverage(std::vector<uint8_t> const& h, uint8_t sentinel, int64_t inner) {
  SfCoverage c;
  c.bytes = static_cast<int64_t>(h.size());
  const int64_t groupBytes = (inner / p2m3::kSfBlock / 4) * 32;  // R8c4: one 8-row tile
  if (groupBytes <= 0) return c;
  c.groups = (c.bytes + groupBytes - 1) / groupBytes;
  c.groupBytesWrittenMin = groupBytes;
  for (int64_t g = 0; g < c.groups && g < 320; ++g) {
    int64_t n = 0;
    const int64_t lo = g * groupBytes;
    const int64_t hi = std::min<int64_t>(c.bytes, lo + groupBytes);
    for (int64_t i = lo; i < hi; ++i) {
      if (h[static_cast<size_t>(i)] == sentinel) continue;
      ++n;
      c.minByte = std::min<int>(c.minByte, h[static_cast<size_t>(i)]);
      c.maxByte = std::max<int>(c.maxByte, h[static_cast<size_t>(i)]);
    }
    c.written += n;
    if (n > 0) {
      ++c.groupsWritten;
      c.bitmap[g / 64] |= (1ull << (g % 64));
    }
    c.groupBytesWrittenMin = std::min(c.groupBytesWrittenMin, n);
    c.groupBytesWrittenMax = std::max(c.groupBytesWrittenMax, n);
  }
  return c;
}

int launchCase(CubinCase const& c, bool gemm1, LaunchOpts const& o, RoutingPlan const& p,
               int smCount) {
  int const before = g_failures;
  std::string const tag = fmt("gemm%d", gemm1 ? 1 : 2);
  auto bmm = btg::BatchedGemmInterface();
  std::string const fn = functionNameOf(c.fileName);
  auto const* cfgs = bmm.getBatchedGemmConfigs();
  int32_t idx = -1;
  for (size_t i = 0; i < bmm.getNumBatchedGemmConfigs(); ++i) {
    if (cfgs[i].mFunctionName != nullptr && fn == cfgs[i].mFunctionName) idx = static_cast<int32_t>(i);
  }
  if (idx < 0) {
    std::printf("  [FAIL] %s config not found: %s\n", tag.c_str(), fn.c_str());
    ++g_failures;
    return 1;
  }
  auto const& cfg = cfgs[idx];
  auto const& opt = cfg.mOptions;
  check(opt.mTileN == p.tileN, "config tileN matches the routing plan tileN",
        fmt("(%d vs %d)", opt.mTileN, p.tileN));
  if (opt.mTileN != p.tileN) return 1;

  // The transposed GEMM view: M is the weight output-channel dim, N the token
  // dim (trtllm_batched_gemm_runner.cu:331-332 / :355-357).
  btg::BatchedGemmData d{};
  d.mProblemDimensions.mNumBatches = o.experts;
  d.mProblemDimensions.mNumTokens = o.numTokens;
  d.mProblemDimensions.mBatchM = false;  // transposeMmaOutput
  d.mProblemDimensions.mBatchedN = std::vector<int32_t>{};
  d.mProblemDimensions.mM = c.n;
  d.mProblemDimensions.mN = o.numTokens;
  d.mProblemDimensions.mK = c.k;
  d.mProblemDimensions.mValidM = c.n;
  d.mProblemDimensions.mValidN = o.numTokens;
  d.mProblemDimensions.mValidK = c.k;
  d.mProblemDimensions.mMaxNumCtasInTokenDim = p.maxCtas;
  // P2M4_DBG (additive, no effect on the launch): every size and extent this call
  // passes, plus a host assert that the C plane covers the plan's padded rows. A
  // container whose `padded_tokens` does not equal sum_e divUpMul(counts[e], tileN)
  // makes ctaMnLimit run past C, which surfaces as CUDA_ERROR_INVALID_VALUE here.
  {
    CaseSizes const szDbg = caseSizes(c, p, gemm1);
    int64_t sum_pad = 0;
    for (int32_t e = 0; e < o.experts; ++e) {
      int32_t const n_e = p.counts.empty() ? 0 : p.counts[static_cast<size_t>(e)];
      sum_pad += (n_e + p.tileN - 1) / p.tileN * p.tileN;
    }
    std::printf("P2M4_DBG gemm=%d M=%d N=%d K=%d experts=%d tileN=%d tileM=%d maxCtas=%d "
                "paddedC=%d rowsBuf=%lld sumDivUpMul=%lld bytesA=%zu bytesSfA=%zu bytesB=%zu "
                "bytesSfB=%zu bytesC=%zu bytesSfC=%zu smem=%u threads=%u\n",
                gemm1 ? 1 : 0, d.mProblemDimensions.mM, d.mProblemDimensions.mN,
                d.mProblemDimensions.mK, d.mProblemDimensions.mNumBatches, p.tileN,
                static_cast<int>(cfg.mOptions.mTileM), p.maxCtas, p.paddedTokens,
                static_cast<long long>(szDbg.rowsBuf), static_cast<long long>(sum_pad),
                szDbg.bytesA, szDbg.bytesSfA, szDbg.bytesB, szDbg.bytesSfB, szDbg.bytesC,
                szDbg.bytesSfC, cfg.mSharedMemSize, cfg.mNumThreadsPerCTA);
    if (!p.counts.empty()) {
      check(sum_pad == static_cast<int64_t>(p.paddedTokens),
            (tag + " padded_tokens == sum_e divUpMul(counts[e], tileN)").c_str(),
            fmt("(container %d vs routing %lld)", p.paddedTokens, static_cast<long long>(sum_pad)));
      if (sum_pad != static_cast<int64_t>(p.paddedTokens)) return 1;
    }
    check(szDbg.bytesC >= static_cast<size_t>(p.paddedTokens) *
                             static_cast<size_t>(gemm1 ? c.n / 2 : c.n) *
                             static_cast<size_t>(gemm1 ? 1 : 2),
          (tag + " C plane covers paddedTokens rows").c_str(),
          fmt("(bytesC %zu, padded %d)", szDbg.bytesC, p.paddedTokens));
  }

  CaseSizes const sz = caseSizes(c, p, gemm1);
  size_t const wsBytes = bmm.getWorkspaceSizeInBytes(cfg, d);
  std::printf(
      "  %s: GemmMNK=%d %d %d -> transposed M=%d N=%d K=%d, buffers A=%zu SfA=%zu B=%zu SfB=%zu "
      "C=%zu SfC=%zu workspace=%zu\n",
      tag.c_str(), c.m, c.n, c.k, c.n, o.numTokens, c.k, sz.bytesA, sz.bytesSfA, sz.bytesB,
      sz.bytesSfB, sz.bytesC, sz.bytesSfC, wsBytes);

  // M3: build the operands before allocating, so a broken emitter is a host-side
  // failure and never reaches the GPU.
  Emitted em;
  if (o.emittedScales) {
    em = emitCase(c, p, gemm1, o, tag);
    check(em.sfARefOk, (tag + " SfA emit == reference (R128c4)").c_str());
    check(em.sfBRefOk, (tag + " SfB emit == reference").c_str());
    if (gemm1) check(em.contractOk, (tag + " linear [T, K/32] contract accepts our SfB").c_str(),
                     em.contractDetail);
    check(em.values.size() == sz.bytesB && em.sfB.size() == sz.bytesSfB &&
              em.sfA.size() == sz.bytesSfA,
          (tag + " emitted buffer sizes match the device sizes").c_str());
  }

  // A is the per-batch weight stack [numBatches, divUpMul(M,tileM), K]
  // (KernelParamsDecl.h:73-79); one expert's weights is what made the M2 TMA
  // bulk copy fault. B is the activation matrix; for routeAct it is the
  // unpadded [numTokens, K] the gather reads from, otherwise the padded
  // [bufTokens, K] layout that GEMM1 writes. SfB/SfC take the optional --sfpad
  // tail, which a sanitizer bisect can use to prove the exact-size allocation is
  // not the faulting object.
  DevBuf dA = devBuf(tag + ".A", sz.bytesA);
  DevBuf dSfA = devBuf(tag + ".SfA", sz.bytesSfA);
  DevBuf dB = devBuf(tag + ".B", sz.bytesB);
  DevBuf dSfB = devBuf(tag + ".SfB", sz.bytesSfB + static_cast<size_t>(o.sfPad));
  DevBuf dC = devBuf(tag + ".C", sz.bytesC);
  DevBuf dSfC = gemm1 ? devBuf(tag + ".SfC", sz.bytesSfC + static_cast<size_t>(o.sfPad))
                      : DevBuf{tag + ".SfC", nullptr, 0};
  DevBuf dWs = devBuf(tag + ".workspace", wsBytes ? wsBytes : 4);
  DevBuf dTotal = devBuf(tag + ".totalNumPaddedTokens", sizeof(int32_t));
  DevBuf dNonExit = devBuf(tag + ".numNonExitingCtas", sizeof(int32_t));
  DevBuf dBatch = devBuf(tag + ".ctaIdxXyToBatchIdx",
                         static_cast<size_t>(p.maxCtas + o.slack) * sizeof(int32_t));
  DevBuf dMnLimit = devBuf(tag + ".ctaIdxXyToMnLimit",
                           static_cast<size_t>(p.maxCtas + o.slack) * sizeof(int32_t));
  DevBuf dRoute = devBuf(tag + ".routeMap",
                         (p.routeMap.size() + static_cast<size_t>(o.slack)) * sizeof(int32_t));
  check(dA.p && dSfA.p && dB.p && dSfB.p && dC.p && dWs.p && dTotal.p && dNonExit.p && dBatch.p &&
            dMnLimit.p && dRoute.p && (!gemm1 || dSfC.p),
        (tag + " device buffers allocated").c_str());
  if (o.emittedScales) {
    // 0x11 = both E2M1 nibbles are 1.0; the weight magnitudes come from SfA.
    if (dA.p != nullptr) cudaMemset(dA.p, 0x11, sz.bytesA);
    upload(dB, em.values.data(), em.values.size());
    upload(dSfA, em.sfA.data(), em.sfA.size());
    upload(dSfB, em.sfB.data(), em.sfB.size());
    if (gemm1 && dSfC.p != nullptr) cudaMemset(dSfC.p, 0xAA, sz.bytesSfC);
    std::printf("  BUF_SRC %s A=0x11-weight-nibbles B=our-quantizer SfA=our-r128c4 "
                "SfB=our-%s SfC=%s sfpad=%d\n",
                tag.c_str(), p2m3::sf_layout_name(sz.layoutSfB),
                gemm1 ? "kernel-writes-sentinel-0xAA" : "unused", o.sfPad);
  }

  // M3: the device quantizer must reproduce the CPU twin bit for bit before its
  // bytes are the operand. Only an nvcc build can contain the kernel; the host
  // twin's bytes are what gets uploaded either way.
  if (o.emittedScales && o.deviceQuant) {
#if defined(__CUDACC__)
    std::vector<uint16_t> const act = make_activation_bf16(sz.rowsB, c.k, gemm1 ? 1u : 2u);
    std::vector<uint8_t> dq, dsf;
    std::string detail;
    int const bad = p2m3::device_quantize_parity(act.data(), static_cast<int>(sz.rowsB),
                                                 static_cast<int>(c.k), sz.layoutSfB, &dq, &dsf,
                                                 &detail);
    check(bad == 0, (tag + " device quantizer == CPU twin (bitwise)").c_str(), detail);
    check(dq == em.values && dsf == em.sfB,
          (tag + " device kernel bytes == the emitted bytes").c_str());
#else
    std::printf("  [note] %s: device quantizer parity needs an nvcc build; host twin only\n",
                tag.c_str());
#endif
  }


  // Routing inputs, from the plan. The slack is allocated but not filled: the
  // kernel never reads it by contract, it is only there to turn a real
  // one-past-the-end read into a clean run instead of a guard-page fault.
  std::vector<int32_t> hTotal(1, p.paddedTokens);
  std::vector<int32_t> hNonExit(1, p.numNonExitingCtas);
  upload(dTotal, hTotal.data(), sizeof(int32_t));
  upload(dNonExit, hNonExit.data(), sizeof(int32_t));
  upload(dBatch, p.ctaBatch.data(), p.ctaBatch.size() * sizeof(int32_t));
  upload(dMnLimit, p.ctaMnLimit.data(), p.ctaMnLimit.size() * sizeof(int32_t));
  upload(dRoute, p.routeMap.data(), p.routeMap.size() * sizeof(int32_t));

  // Epilogue scalars. GEMM1's fused gated act reads clampLimit / alpha / beta
  // per expert; GEMM2 (no fused act) passes nullptr exactly like flashinfer's
  // Gemm2 runner (trtllm_fused_moe_runner.cu:605-606). The PTX of both cubins
  // confirms it: gemm1 loads param+848/856/864 and gemm2 loads none of them.
  DevBuf dClamp{tag + ".clampLimit"};
  DevBuf dAlpha{tag + ".gatedActAlpha"};
  DevBuf dBeta{tag + ".gatedActBeta"};
  DevBuf dScaleAct{tag + ".scaleAct"};
  DevBuf dScaleGate{tag + ".scaleGate"};
  DevBuf dScaleC = devBuf(tag + ".scaleC", sizeof(float));
  fillFloats(dScaleC, 1.0f, 1);
  if (gemm1) {
    size_t const nS = o.perExpertScalars ? static_cast<size_t>(o.experts) : 1;
    dClamp = devBuf(tag + ".clampLimit", nS * sizeof(float));
    dAlpha = devBuf(tag + ".gatedActAlpha", nS * sizeof(float));
    dBeta = devBuf(tag + ".gatedActBeta", nS * sizeof(float));
    dScaleAct = devBuf(tag + ".scaleAct", nS * sizeof(float));
    dScaleGate = devBuf(tag + ".scaleGate", nS * sizeof(float));
    fillFloats(dClamp, 10.0f, nS);  // DSV4 clamp: gate one-sided 10, up +-10
    fillFloats(dAlpha, 1.0f, nS);
    fillFloats(dBeta, 0.0f, nS);
    fillFloats(dScaleAct, 1.0f, nS);
    fillFloats(dScaleGate, 1.0f, nS);
  }

  d.mInputBuffers.mPtrA = dA.p;
  d.mInputBuffers.mPtrSfA = dSfA.p;
  d.mInputBuffers.mPtrB = dB.p;
  d.mInputBuffers.mPtrSfB = dSfB.p;
  d.mInputBuffers.mPtrBias = nullptr;
  d.mInputBuffers.mPtrPermutedIdxToBiasRowIdx = nullptr;
  d.mInputBuffers.mPtrScaleC = static_cast<float const*>(dScaleC.p);
  d.mInputBuffers.mPtrScaleAct = gemm1 ? static_cast<float const*>(dScaleAct.p) : nullptr;
  d.mInputBuffers.mPtrScaleGate = gemm1 ? static_cast<float const*>(dScaleGate.p) : nullptr;
  d.mInputBuffers.mPtrClampLimit = gemm1 ? static_cast<float const*>(dClamp.p) : nullptr;
  d.mInputBuffers.mPtrGatedActAlpha = gemm1 ? static_cast<float const*>(dAlpha.p) : nullptr;
  d.mInputBuffers.mPtrGatedActBeta = gemm1 ? static_cast<float const*>(dBeta.p) : nullptr;
  d.mInputBuffers.mPtrPerTokenSfA = nullptr;
  d.mInputBuffers.mPtrPerTokenSfB = nullptr;
  d.mInputBuffers.mPtrRouteMap = gemm1 ? static_cast<int32_t const*>(dRoute.p) : nullptr;
  d.mInputBuffers.mPtrTotalNumPaddedTokens = static_cast<int32_t const*>(dTotal.p);
  d.mInputBuffers.mPtrNumNonExitingCtas = static_cast<int32_t const*>(dNonExit.p);
  d.mInputBuffers.mPtrCtaIdxXyToBatchIdx = static_cast<int32_t const*>(dBatch.p);
  d.mInputBuffers.mPtrCtaIdxXyToMnLimit = static_cast<int32_t const*>(dMnLimit.p);
  d.mOutputBuffers.mPtrC = dC.p;
  d.mOutputBuffers.mPtrSfC = gemm1 ? dSfC.p : nullptr;

  std::vector<int32_t> grid = bmm.getLaunchGrid(bmm.getOptionsFromConfigAndData(cfg, d),
                                                d.mProblemDimensions.mMaxNumCtasInTokenDim, smCount);
  btg::BatchedGemmInterface::ModuleCache cache;
  auto const err = bmm.run(cfg, dWs.p, d, nullptr, smCount, /*usePdl=*/false, nullptr, cache);
  cudaError_t const ce = cudaDeviceSynchronize();
  std::printf("  %s: grid=(%d,%d) block=%u cluster=(%d,%d,%d) smem=%u\n", tag.c_str(),
              grid.size() > 0 ? grid[0] : 0, grid.size() > 1 ? grid[1] : 0, cfg.mNumThreadsPerCTA,
              opt.mClusterDimX, opt.mClusterDimY, opt.mClusterDimZ, cfg.mSharedMemSize);
  check(err == 0, (tag + " run returned 0").c_str(), fmt("(%d)", err));
  check(ce == cudaSuccess, (tag + " stream synchronised cleanly").c_str(), cudaGetErrorName(ce));

  // Numeric scan of what the kernel produced from OUR buffers. GEMM1's fused
  // gated act halves the C store, so only the first M/2 columns are written;
  // GEMM2's C is the full bf16 [rowsBuf, M].
  if (o.emittedScales && ce == cudaSuccess) {
    int64_t const nC = gemm1 ? sz.rowsBuf * (c.n / 2) : sz.rowsBuf * c.n;
    const size_t cBytesN = static_cast<size_t>(nC) * (gemm1 ? 1 : 2);
    std::vector<uint8_t> cBytes(cBytesN, 0);
    const bool gotC = dC.p != nullptr &&
                      cudaMemcpy(cBytes.data(), dC.p, cBytesN, cudaMemcpyDeviceToHost) == cudaSuccess;
    CStats const cs = gotC ? statsOf(cBytes, !gemm1) : CStats{};
    std::printf("  C_STATS %s dtype=%s n=%lld nonfinite=%lld nonzero=%lld min=%.6g max=%.6g "
                "mean=%.6g\n",
                tag.c_str(), gemm1 ? "e4m3" : "bf16", static_cast<long long>(cs.n),
                static_cast<long long>(cs.nonFinite), static_cast<long long>(cs.nonZero), cs.min,
                cs.max, cs.mean);
    check(cs.ok && cs.nonFinite == 0, (tag + " C is finite").c_str());
    if (gemm1) {
      std::vector<uint8_t> sfBytes(sz.bytesSfC, 0);
      const bool gotSf = dSfC.p != nullptr &&
                         cudaMemcpy(sfBytes.data(), dSfC.p, sz.bytesSfC, cudaMemcpyDeviceToHost) ==
                             cudaSuccess;
      if (gotC && gotSf) {
        // Coverage contract, derived from the plan rather than assumed: the
        // kernel writes one E8M0 byte per (real padded row, 32-channel block) and
        // nothing for the padding rows inside an expert's last 8-row tile, so
        //   written == pairs * (M/2/32)      groupsWritten == active CTAs
        // At 64 tokens that is 384*64 = 24576 bytes over 60 groups - exactly what
        // the lease reported; the earlier "48 of 76" reading was a miscount.
        int64_t const expectBytes = static_cast<int64_t>(p.pairs) * (c.n / 2 / 32);
        int64_t const expectGroups = p.numNonExitingCtas;
        SfCoverage const cov = sfCoverage(sfBytes, 0xAA, c.n / 2);
        std::printf("  SF_COVER %s buf=SfC layout=r8c4 bytes=%zu written=%lld groups=%lld/%lld "
                    "bitmap=0x%016llx %016llx %016llx group_bytes=[%lld..%lld] byte_range=[%d..%d]\n",
                    tag.c_str(), sz.bytesSfC, static_cast<long long>(cov.written),
                    static_cast<long long>(cov.groupsWritten),
                    static_cast<long long>(cov.groups),
                    static_cast<unsigned long long>(cov.bitmap[2]),
                    static_cast<unsigned long long>(cov.bitmap[1]),
                    static_cast<unsigned long long>(cov.bitmap[0]),
                    static_cast<long long>(cov.groupBytesWrittenMin),
                    static_cast<long long>(cov.groupBytesWrittenMax), cov.minByte, cov.maxByte);
        std::printf("  SF_EXPECT %s pairs=%d blocks_per_row=%lld -> bytes=%lld groups=%lld\n",
                    tag.c_str(), p.pairs, static_cast<long long>(c.n / 2 / 32),
                    static_cast<long long>(expectBytes), static_cast<long long>(expectGroups));
        check(cov.written == expectBytes,
              (tag + " SfC covers one byte per (real row, 32-channel block)").c_str(),
              fmt("(%lld vs %lld)", static_cast<long long>(cov.written),
                  static_cast<long long>(expectBytes)));
        check(cov.groupsWritten == expectGroups,
              (tag + " SfC covers exactly the active CTAs").c_str(),
              fmt("(%lld vs %lld)", static_cast<long long>(cov.groupsWritten),
                  static_cast<long long>(expectGroups)));
        Golden const g = gemm1Golden(em, p, c, sz, cBytes, sfBytes);
        std::printf("  GOLDEN %s %s active=%lld/%lld maxabs_code=%d\n", tag.c_str(),
                    g.detail.c_str(), static_cast<long long>(g.activeNonZero),
                    static_cast<long long>(g.activeCells), g.maxAbsCode);
        if (g.total > 0) {
          std::printf("  GOLDEN %s pairing gate-first: exact=%lld/%lld within1=%lld | pairing "
                      "up-first: exact=%lld/%lld within1=%lld | sf byte: exact=%lld/%lld "
                      "within1=%lld | best shift row%+d block%+d\n",
                      tag.c_str(), static_cast<long long>(g.exact[0]),
                      static_cast<long long>(g.total), static_cast<long long>(g.within1[0]),
                      static_cast<long long>(g.exact[1]),
                      static_cast<long long>(g.within1[1]),
                      static_cast<long long>(g.sfExact), static_cast<long long>(g.sfTotal),
                      static_cast<long long>(g.sfWithin1), g.shiftDr, g.shiftDcb);
          const int64_t bestExact = std::max(g.exact[0], g.exact[1]);
          const int64_t bestWithin1 = std::max(g.within1[0], g.within1[1]);
          check(bestExact * 10 >= g.total * 9,
                (tag + " C matches the host reference (>=90% exact codes)").c_str(),
                fmt("(%lld/%lld)", static_cast<long long>(bestExact),
                    static_cast<long long>(g.total)));
          check(bestWithin1 == g.total, (tag + " C matches within one E4M3 code").c_str(),
                fmt("(%lld/%lld)", static_cast<long long>(bestWithin1),
                    static_cast<long long>(g.total)));
          check(g.sfExact * 10 >= g.sfTotal * 9,
                (tag + " C scale byte == floor(log2(amax)) + 119").c_str(),
                fmt("(%lld/%lld)", static_cast<long long>(g.sfExact),
                    static_cast<long long>(g.sfTotal)));
        }
        if (g.total > 0) {
          check(g.activeNonZero * 20 >= g.activeCells,
                (tag + " C has live values in the active rows").c_str(),
                fmt("(%lld/%lld)", static_cast<long long>(g.activeNonZero),
                    static_cast<long long>(g.activeCells)));
        } else {
          std::printf("  [note] %s: no real rows in this plan, golden skipped\n", tag.c_str());
        }
      } else {
        check(false, (tag + " C/SfC read back for the golden check").c_str());
      }
    } else {
      check(cs.nonZero > cs.n / 2, (tag + " C is non-degenerate").c_str());
    }
  }

  int const rc = (g_failures == before) ? 0 : 1;
  std::printf(
      "LAUNCH_GEMM gemm=%d rc=%d run=%d sync=%s route=%s scalars=%s slack=%d numTokens=%d "
      "experts=%d paddedTokens=%d maxCtas=%d activeCtas=%d grid=%dx%d\n",
      gemm1 ? 1 : 2, rc, err, cudaGetErrorName(ce), o.syntheticRoute ? "synthetic-M2" : "real-topk",
      o.perExpertScalars ? "per-expert" : "single-scalar", o.slack, o.numTokens, o.experts,
      p.paddedTokens, p.maxCtas, p.numNonExitingCtas, grid.size() > 0 ? grid[0] : 0,
      grid.size() > 1 ? grid[1] : 0);
  return rc;
}

int gpuLaunch(LaunchOpts const& o) {
  CUresult r = cuInit(0);
  if (r != CUDA_SUCCESS) return std::printf("cuInit: %s\n", cuStr(r)), 1;
  CUdevice cd;
  cuDeviceGet(&cd, 0);
  char devName[128] = {0};
  cuDeviceGetName(devName, sizeof(devName), cd);
  int smCount = 0;
  cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cd);
  CUcontext ctx;
  // CUDA 13 renamed cuCtxCreate to cuCtxCreate_v4 (extra CUctxCreateParams).
  // The primary context is what an inference engine actually runs in, and it
  // needs no params struct, so retain that instead.
  if (cuDevicePrimaryCtxRetain(&ctx, cd) != CUDA_SUCCESS) {
    std::fprintf(stderr, "cuDevicePrimaryCtxRetain failed\n");
    return 2;
  }
  // Retaining the primary context does not make it current; every cu* call
  // below (cuModuleLoadData, cuModuleGetFunction, cuFuncGetAttribute) and the
  // cudaMalloc/cudaMemcpy ones in launchCase need it current.
  if (cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
    std::fprintf(stderr, "cuCtxSetCurrent failed\n");
    return 2;
  }
  std::printf("== device %s SMs=%d ==\n", devName, smCount);

  int32_t const tileN1 = tileNOf(kCases[0]);
  int32_t const tileN2 = tileNOf(kCases[1]);
  check(tileN1 > 0 && tileN1 == tileN2, "both tactics use the same token-dim tile",
        fmt("(%d, %d)", tileN1, tileN2));
  if (tileN1 <= 0 || tileN1 != tileN2) return 1;

  RoutingPlan const plan = makePlan(o, tileN1);
  printPlan(plan, o);
  checkPlan(plan);
  if (o.gemm1) launchCase(kCases[0], true, o, plan, smCount);
  if (o.gemm2) launchCase(kCases[1], false, o, plan, smCount);

  cuDevicePrimaryCtxRelease(cd);
  std::printf("--launch: %d failure(s)\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}

// The M4 parity instrument lives in its own header so that the M2/M3 launch
// path above stays untouched: it only adds the --parity-dump/--parity-input
// modes (same binary, same build).
#include "p2-m4-parity.h"
}  // namespace

int main(int argc, char** argv) {
  std::string const mode = argc > 1 ? argv[1] : "--dry-run";
  LaunchOpts opts;
  // --parity-dump/--parity-input take their directory as the first positional
  // argument (the other modes take only --knob value pairs).
  int argStart = 2;
  if ((mode == "--parity-dump" || mode == "--parity-input") && argc > 2 && argv[2][0] != '-') {
    if (mode == "--parity-dump") {
      opts.parityDumpDir = argv[2];
    } else {
      opts.parityInputDir = argv[2];
    }
    argStart = 3;
  }
  for (int i = argStart; i + 1 < argc; i += 2) {
    char const* k = argv[i];
    char const* v = argv[i + 1];
    if (std::strcmp(k, "--numtokens") == 0) {
      opts.numTokens = std::atoi(v);
    } else if (std::strcmp(k, "--experts") == 0) {
      opts.experts = std::atoi(v);
    } else if (std::strcmp(k, "--slack") == 0) {
      opts.slack = std::atoi(v);
    } else if (std::strcmp(k, "--gemm") == 0) {
      opts.gemm1 = std::strcmp(v, "2") != 0;
      opts.gemm2 = std::strcmp(v, "1") != 0;
    } else if (std::strcmp(k, "--route") == 0) {
      opts.syntheticRoute = std::strcmp(v, "synthetic") == 0;
    } else if (std::strcmp(k, "--scalars") == 0) {
      opts.perExpertScalars = std::strcmp(v, "scalar") != 0;
    } else if (std::strcmp(k, "--quant") == 0) {
      opts.emittedScales = std::strcmp(v, "synthetic") != 0;
    } else if (std::strcmp(k, "--sfpad") == 0) {
      opts.sfPad = std::atoi(v);
    } else if (std::strcmp(k, "--device-quant") == 0) {
      opts.deviceQuant = std::atoi(v) != 0;
    } else if (std::strcmp(k, "--parity-dump") == 0) {
      opts.parityDumpDir = v;
    } else if (std::strcmp(k, "--parity-input") == 0) {
      opts.parityInputDir = v;
    } else if (std::strcmp(k, "--parity-out") == 0) {
      opts.parityOutFile = v;
    } else if (std::strcmp(k, "--parity-cpu-only") == 0) {
      opts.parityCpuOnly = std::atoi(v) != 0;
    } else if (std::strcmp(k, "--rows") == 0) {
      std::printf("  note: --rows is obsolete (one token-dim CTA covers tileN rows)\n");
    } else {
      std::printf("  note: ignoring unknown knob %s\n", k);
    }
  }
  std::printf(
      "P2-M3 trtllm-gen BMM ABI probe\n  cubin root = %s\n  mode       = %s\n"
      "  shape      = tokens=%d topK=%d experts=%d route=%s gemms=%s%s scalars=%s slack=%d\n"
      "  numerics   = quant=%s sfpad=%d device-quant=%d\n\n",
      rootDir().c_str(), mode.c_str(), opts.numTokens, kTopK, opts.experts,
      opts.syntheticRoute ? "synthetic-M2" : "real-topk", opts.gemm1 ? "1" : "",
      opts.gemm2 ? (opts.gemm1 ? "+2" : "2") : "", opts.perExpertScalars ? "per-expert" : "scalar",
      opts.slack, opts.emittedScales ? "emitted" : "synthetic-zero", opts.sfPad,
      opts.deviceQuant ? 1 : 0);
  if (mode == "--dry-run") return dryRun(opts);
  if (mode == "--load") return gpuLoad();
  if (mode == "--launch") return gpuLaunch(opts);
  if (mode == "--parity-dump") return parity::dumpMode(opts);
  if (mode == "--parity-input") return parity::inputMode(opts);
  std::printf(
      "usage: %s [--dry-run|--load|--launch] [--numtokens N] [--experts E] [--gemm 1|2|both]\n"
      "          [--route real|synthetic] [--scalars perexpert|scalar] [--slack N]\n"
      "          [--quant emitted|synthetic] [--sfpad BYTES] [--device-quant 0|1]\n"
      "          [--parity-dump DIR] [--parity-input DIR] [--parity-out FILE]\n"
      "          [--parity-cpu-only 0|1]\n",
      argv[0]);
  return 2;
}
