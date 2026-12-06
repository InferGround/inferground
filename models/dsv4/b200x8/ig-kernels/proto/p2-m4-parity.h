/* P2-M4: the GEMM1 parity instrument.
 *
 * Included at the end of p2-m2-trtllm-bmm-abi.cu's anonymous namespace, so it
 * sees the M2/M3 machinery (CubinCase, RoutingPlan, emitCase, DevBuf, the
 * vendored BatchedGemmInterface) without changing it.
 *
 * THE QUESTION. GEMM1's per-channel C values disagree with our host golden
 * reference 22.6% (t64) / 34.4% (t384) of the time after the E2M1 code fix, and
 * three explanations are already excluded: the gather row (routeMap row 3/32,
 * best token row 7/32), the gate/up pairing (gate-first 1904 vs up-first 192
 * within-one) and rounding (exact 1850 vs within-one 1904). So either our
 * *marshalling* is wrong or our *golden model* is. The only way to settle it is
 * to run the reference implementation and our own driver on identical operand
 * bytes and compare.
 *
 * THE INSTRUMENT.
 *   --parity-dump <dir>    host only. Emits every operand as raw
 *                          little-endian bytes plus manifest.txt: shapes,
 *                          dtypes, scale layouts and the sha256 of every
 *                          buffer. The activations and their scales come from
 *                          the same emitCase() the --quant emitted path uses,
 *                          so the parity run cannot drift from the prototype.
 *   --parity-input <dir>   loads exactly those bytes (each sha256 re-verified),
 *                          rebuilds the routing plan from the dumped maps,
 *                          evaluates the golden under every candidate row
 *                          pairing, and runs the fused chain on the GPU:
 *                            GEMM1 -> C codes + R8c4 C scales
 *                            GEMM2 -> chained on GEMM1's own C/SfC, because
 *                                     GEMM1's C *is* GEMM2's B and GEMM1's
 *                                     R8c4 SfC *is* GEMM2's SfB (the fused MoE
 *                                     chain, no re-quantization anywhere).
 *                          --parity-cpu-only 1 stops after the golden.
 *   --parity-out <file>    one self-describing container: key=value header +
 *                          payload, same format the python side writes.
 *
 * WHY GEMM2 IS A SELECTION MATRIX. flashinfer's public FP4 op refuses
 * return_activation_output (csrc/trtllm_fused_moe_kernel_launcher.cu:2059) and
 * with do_finalize=False it only returns gemm2_output, so GEMM1's intermediate
 * is unreachable from python. With a GEMM2 weight matrix that has exactly one
 * E2M1 nibble of 1.0 per output row (at k = j % intermediate) and scale byte
 * 127, each fp32 accumulation is a single exact product, so gemm2_output[r, j]
 * is the bit-exact dequantized value of GEMM1's C[r, j % intermediate]. That
 * makes the reference's per-channel GEMM1 output readable *and* keeps the
 * operands layout-trivial (constant scales, one nibble per row). The prototype
 * runs the same bytes through the same cubin and checks the identity on the
 * device (P2M4_IDENTITY), so the mapping is proven, not assumed.
 *
 * WHY THE PAIRING MODELS. The fused gated-act epilogue pairs two rows of a
 * 128-row epilogue tile, and the reference pre-permutes the weight rows
 * (reorder_rows_for_gated_act_gemm + get_shuffle_matrix_a_row_indices,
 * flashinfer/fused_moe/core.py:160-263 and flashinfer/utils.py:967-1034) so
 * that channel c of the *stored* output comes from physical rows
 *   L^-1(c) = shuffle(2c)       (c < M/2, the two-sided "w3"/up half)
 *   L^-1(c) = shuffle(2c + 1)   (c >= M/2, the silu "w1"/gate half)
 * Our golden has so far assumed the *logical* pairing (row m, row m + M/2).
 * Every plausible model is scored against both implementations, so the pairing
 * is decided by data instead of by reading a header.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
namespace parity {

// ---- SHA-256 (FIPS 180-4): the dump carries its own integrity check --------
inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

struct Sha256 {
  uint32_t h[8];
  uint64_t bytes{0};
  uint8_t buf[64];
  size_t bufLen{0};

  Sha256() {
    static uint32_t const iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    for (int i = 0; i < 8; ++i) h[i] = iv[i];
  }

  static uint32_t const* kTable() {
    static uint32_t const k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
        0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
        0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
        0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    return k;
  }

  void block(uint8_t const* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) | (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
             (static_cast<uint32_t>(p[4 * i + 2]) << 8) | static_cast<uint32_t>(p[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t const s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t const s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    uint32_t const* k = kTable();
    for (int i = 0; i < 64; ++i) {
      uint32_t const s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      uint32_t const ch = (e & f) ^ (~e & g);
      uint32_t const t1 = hh + s1 + ch + k[i] + w[i];
      uint32_t const s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      uint32_t const maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t const t2 = s0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }

  void update(void const* data, size_t n) {
    auto const* p = static_cast<uint8_t const*>(data);
    bytes += static_cast<uint64_t>(n);
    while (n > 0) {
      size_t const take = std::min(n, sizeof(buf) - bufLen);
      std::memcpy(buf + bufLen, p, take);
      bufLen += take;
      p += take;
      n -= take;
      if (bufLen == sizeof(buf)) {
        block(buf);
        bufLen = 0;
      }
    }
  }

  void final(uint8_t out[32]) {
    uint64_t const bits = bytes * 8;
    uint64_t const bodyBytes = bytes;
    uint8_t const pad[64] = {0x80};
    size_t const padLen = (bodyBytes % 64 < 56) ? (56 - bodyBytes % 64) : (120 - bodyBytes % 64);
    update(pad, padLen);
    uint8_t tail[8];
    for (int i = 0; i < 8; ++i) tail[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    update(tail, 8);
    for (int i = 0; i < 8; ++i) {
      out[4 * i] = static_cast<uint8_t>(h[i] >> 24);
      out[4 * i + 1] = static_cast<uint8_t>(h[i] >> 16);
      out[4 * i + 2] = static_cast<uint8_t>(h[i] >> 8);
      out[4 * i + 3] = static_cast<uint8_t>(h[i]);
    }
  }
};

std::string hexOf(void const* data, size_t n) {
  auto const* p = static_cast<uint8_t const*>(data);
  static char const* digits = "0123456789abcdef";
  std::string s;
  s.resize(n * 2);
  for (size_t i = 0; i < n; ++i) {
    s[2 * i] = digits[p[i] >> 4];
    s[2 * i + 1] = digits[p[i] & 15];
  }
  return s;
}

std::string sha256Hex(void const* data, size_t n) {
  Sha256 h;
  h.update(data, n);
  uint8_t d[32];
  h.final(d);
  return hexOf(d, sizeof(d));
}

// ---- key = value text (manifest and container header) ----------------------
struct Kv {
  std::vector<std::pair<std::string, std::string>> items;

  void set(std::string const& k, std::string const& v) {
    for (auto& it : items) {
      if (it.first == k) {
        it.second = v;
        return;
      }
    }
    items.push_back({k, v});
  }
  void setInt(std::string const& k, int64_t v) { set(k, std::to_string(v)); }
  bool has(std::string const& k) const {
    for (auto const& it : items) {
      if (it.first == k) return true;
    }
    return false;
  }
  std::string get(std::string const& k, std::string const& def = std::string()) const {
    for (auto const& it : items) {
      if (it.first == k) return it.second;
    }
    return def;
  }
  int64_t asInt(std::string const& k, int64_t def) const {
    std::string const v = get(k);
    return v.empty() ? def : std::strtoll(v.c_str(), nullptr, 10);
  }
  bool asBool(std::string const& k, bool def) const {
    std::string const v = get(k);
    return v.empty() ? def : (v == "1" || v == "true" || v == "yes");
  }
  std::vector<float> asFloats(std::string const& k) const {
    std::vector<float> out;
    std::string const v = get(k);
    char const* p = v.c_str();
    while (*p != '\0') {
      char* end = nullptr;
      float const f = std::strtof(p, &end);
      if (end == p) break;
      out.push_back(f);
      p = end;
      while (*p == ',' || *p == ' ') ++p;
    }
    return out;
  }
  static std::string floatsToString(std::vector<float> const& v) {
    std::string s;
    char buf[32];
    for (size_t i = 0; i < v.size(); ++i) {
      std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v[i]));
      if (i) s += ",";
      s += buf;
    }
    return s;
  }
  static std::string shapeToString(std::vector<int64_t> const& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
  }
  bool writeTo(std::string const& path) const {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    std::fprintf(f, "# P2-M4 parity key=value file. '#' starts a comment line.\n");
    for (auto const& it : items) std::fprintf(f, "%s = %s\n", it.first.c_str(), it.second.c_str());
    std::fclose(f);
    return true;
  }
  bool readFrom(std::string const& path) {
    std::string text;
    if (!readFile(path, &text)) return false;
    parse(text);
    return true;
  }
  void parse(std::string const& text) {
    size_t pos = 0;
    while (pos < text.size()) {
      size_t eol = text.find('\n', pos);
      if (eol == std::string::npos) eol = text.size();
      std::string line = text.substr(pos, eol - pos);
      pos = eol + 1;
      if (line.empty() || line[0] == '#') continue;
      size_t const eq = line.find('=');
      if (eq == std::string::npos) continue;
      std::string key = line.substr(0, eq);
      std::string val = line.substr(eq + 1);
      size_t ke = 0;
      for (size_t i = 0; i < key.size(); ++i) {
        if (key[i] != ' ' && key[i] != '\t' && key[i] != '\r') key[ke++] = key[i];
      }
      key.resize(ke);
      size_t b = 0;
      while (b < val.size() && (val[b] == ' ' || val[b] == '\t' || val[b] == '\r')) ++b;
      size_t e = val.size();
      while (e > b && (val[e - 1] == ' ' || val[e - 1] == '\t' || val[e - 1] == '\r')) --e;
      set(key, val.substr(b, e - b));
    }
  }
};

bool writeBytes(std::string const& path, void const* data, size_t bytes) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) return false;
  bool const ok = bytes == 0 || std::fwrite(data, 1, bytes, f) == bytes;
  std::fclose(f);
  return ok;
}

bool readBytes(std::string const& path, std::vector<uint8_t>* out, int64_t expectBytes) {
  std::string s;
  if (!readFile(path, &s)) return false;
  if (expectBytes >= 0 && static_cast<int64_t>(s.size()) != expectBytes) return false;
  out->assign(s.begin(), s.end());
  return true;
}

// ---- the reference's weight-row permutation -------------------------------
//
// flashinfer/utils.py:967-1034: srcToDstBlk32RowMap = {0,8,16,24,1,9,...} tiled
// in 32-row groups, chosen because the epilogue tile is 128 rows.
// flashinfer/fused_moe/core.py:214-263: the first M/2 rows alternate with the
// second M/2, so dst[2i] = src[i] and dst[2i+1] = src[M/2 + i].
// The caller stores dst[p] = src[permute0[shuffleInv(p)]], hence the physical
// row that carries logical row c is
//   L^-1(c) = shuffle(2c)      for c <  M/2
//   L^-1(c) = shuffle(2c + 1 - M) for c >= M/2
// with shuffle(q) = 32*(q/32) + 8*((q%32)%4) + ((q%32)/4).
int64_t shuffleRow(int64_t q) {
  int64_t const inner = q % 32;
  return (q / 32) * 32 + 8 * (inner % 4) + inner / 4;
}
int64_t shuffleRowInv(int64_t p) {
  int64_t const inner = p % 32;
  return (p / 32) * 32 + 4 * (inner % 8) + inner / 8;
}

// ---- the candidate gate/up row-pairing models -----------------------------
//
// Every model answers one question in *physical* rows (which is what both
// implementations read): for stored output channel m, which row carries its
// gate (the silu half, x1) and which its up (the two-sided half, x0)?
struct PairingModel {
  char const* name;
  int kind;
  bool swap;
};

PairingModel const kPairingModels[] = {
    {"local_gate_first", 0, false},  // gate = m, up = m + M/2 (our golden so far)
    {"local_up_first", 0, true},     // gate = m + M/2, up = m
    {"w31", 1, false},               // the reference permutation, w3 (up) at even rows
    {"w31_swap", 1, true},
    {"interleave", 2, false},        // the same interleave without the 32-row shuffle
    {"interleave_swap", 2, true},
    {"tile64", 3, false},            // the two halves of a 128-row epilogue tile
    {"tile64_swap", 3, true},
};
int const kNumPairingModels = static_cast<int>(sizeof(kPairingModels) / sizeof(kPairingModels[0]));

void pairingRows(int modelIdx, int64_t m, int64_t m2, int64_t* gateRow, int64_t* upRow) {
  PairingModel const& p = kPairingModels[modelIdx];
  int64_t g = 0, u = 0;
  switch (p.kind) {
    case 0:
      g = m;
      u = m + m2;
      break;
    case 1:
      g = shuffleRow(2 * m + 1);
      u = shuffleRow(2 * m);
      break;
    case 2:
      g = 2 * m + 1;
      u = 2 * m;
      break;
    default: {
      int64_t const tile = m / 64;
      int64_t const i = m % 64;
      g = tile * 128 + 64 + i;
      u = tile * 128 + i;
      break;
    }
  }
  if (p.swap) {
    int64_t const t = g;
    g = u;
    u = t;
  }
  *gateRow = g;
  *upRow = u;
}

// ---- operands -------------------------------------------------------------
uint8_t const kW1Fill = 0x11;   // both E2M1 nibbles are code 1 = 0.5
uint8_t const kSfA2Fill = 127;  // E8M0 exponent 0 = 1.0

struct Operands {
  int64_t tokens{0}, topK{0}, experts{0}, tileN{0}, hidden{0}, inter{0};
  int64_t maxCtas{0}, paddedTokens{0}, numNonExitingCtas{0}, rowsBuf{0}, slack{0};
  std::vector<float> clampLimit, alpha, beta;
  std::vector<uint8_t> hiddenStates, hiddenStatesScale;
  std::vector<uint8_t> w1, sfA1, sfA1Linear, w2, sfA2;
  std::vector<int32_t> routeMap, ctaBatch, ctaMnLimit, topkIds;
  std::vector<float> topkWeights;
  RoutingPlan plan;

  int64_t nbK1() const { return hidden / p2m3::kSfBlock; }
  int64_t nbK2() const { return inter / p2m3::kSfBlock; }
  int64_t m1() const { return 2 * inter; }   // GEMM1 weight rows
  int64_t m2() const { return hidden; }      // GEMM2 weight rows
  int64_t m2cols() const { return inter; }   // GEMM1's stored (fused-act) columns
  int64_t bytesA1() const { return experts * m1() * (hidden / 2); }
  int64_t bytesA2() const { return experts * m2() * (inter / 2); }
  int64_t bytesB1() const { return tokens * hidden; }
  int64_t bytesSfB1() const { return tokens * nbK1(); }
  int64_t bytesC1() const { return rowsBuf * m2cols(); }
  int64_t bytesSfC1() const { return p2m3::sf_bytes(p2m3::SfLayout::R8c4, rowsBuf, m2cols()); }
  int64_t bytesC2() const { return rowsBuf * m2() * 2; }
};

char const* const kFnHiddenStates = "hidden_states.bin";
char const* const kFnHiddenStatesScale = "hidden_states_scale.bin";
char const* const kFnW1 = "gemm1_weights.bin";
char const* const kFnSfA1 = "gemm1_weights_scale.bin";
char const* const kFnSfA1Linear = "gemm1_weights_scale_linear.bin";
char const* const kFnW2 = "gemm2_weights.bin";
char const* const kFnSfA2 = "gemm2_weights_scale.bin";
char const* const kFnRoute = "route_map.bin";
char const* const kFnCtaBatch = "cta_batch.bin";
char const* const kFnCtaMnLimit = "cta_mn_limit.bin";
char const* const kFnTopkIds = "topk_ids.bin";
char const* const kFnTopkWeights = "topk_weights.bin";

// A one-E2M1-nibble selection matrix: output row j reads channel j % k2 of the
// intermediate, so GEMM2's output column j is a bit-exact copy of GEMM1's
// C column j % k2 (one exact product, 2047 exact zeros).
void buildSelectionWeights(int64_t experts, int64_t m2, int64_t k2, std::vector<uint8_t>* w2) {
  int64_t const rowBytes = k2 / 2;
  w2->assign(static_cast<size_t>(experts * m2 * rowBytes), 0);
  for (int64_t e = 0; e < experts; ++e) {
    for (int64_t j = 0; j < m2; ++j) {
      int64_t const c = j % k2;
      uint8_t* row = w2->data() + static_cast<size_t>((e * m2 + j) * rowBytes);
      row[c / 2] = static_cast<uint8_t>((c % 2 == 0) ? 0x02 : 0x20);  // code 2 = 1.0
    }
  }
}

// The twelve files of the dump, in manifest order. `fill` marks the two
// constant buffers that are documented as a fill rule plus the sha256 of the
// materialized bytes instead of hundreds of MiB of dump; both sides materialize
// the fill and compare its hash, so "identical bytes" stays a checked property.
struct FileSpec {
  char const* name;
  char const* dtype;
  std::vector<int64_t> shape;
  char const* role;
  char const* fill;
};

std::vector<FileSpec> fileSpecs(Operands const& o) {
  int64_t const nb1 = o.nbK1(), nb2 = o.nbK2();
  return {
      {kFnHiddenStates, "uint8", {o.tokens, o.hidden},
       "E4M3 activation codes [T, K] token-major (flashinfer hidden_states)", ""},
      {kFnHiddenStatesScale, "uint8", {o.tokens, nb1},
       "E8M0 activation scales, LINEAR [T, K/32]", ""},
      {kFnW1, "uint8", {o.experts, o.m1(), o.hidden / 2},
       "MXFP4 GEMM1 weights, 2 nibbles/byte, constant fill (layout invariant)", "0x11"},
      {kFnSfA1, "uint8", {o.experts * o.m1() / 128, nb1 / 4, 32, 4, 4},
       "GEMM1 weight scales: the physical R128c4 bytes the kernel reads", ""},
      {kFnSfA1Linear, "uint8", {o.m1(), nb1},
       "GEMM1 weight scales, LOGICAL [2I, K/32] of one expert (all experts equal)", ""},
      {kFnW2, "uint8", {o.experts, o.m2(), o.inter / 2},
       "MXFP4 GEMM2 selection weights (one code-2 nibble at k = j % I)", ""},
      {kFnSfA2, "uint8", {o.experts * o.m2() / 128, nb2 / 4, 32, 4, 4},
       "GEMM2 weight scales, R128c4, constant fill 127 (=1.0, layout invariant)", "127"},
      {kFnRoute, "int32", {o.maxCtas * o.tileN}, "padded row -> token row", ""},
      {kFnCtaBatch, "int32", {o.maxCtas}, "CTA -> local expert index", ""},
      {kFnCtaMnLimit, "int32", {o.maxCtas}, "CTA -> expanded token limit", ""},
      {kFnTopkIds, "int32", {o.tokens, o.topK},
       "plain expert ids [T, top_k] (what flashinfer's routing kernel consumes)", ""},
      {kFnTopkWeights, "float32", {o.tokens, o.topK},
       "routing weights in [0.25, 0.75) (unused when do_finalize=False)", ""},
  };
}

// ---- the container: magic + u32 header length + key=value header + payload -
// An array, not a pointer: sizeof() has to see the literal, and it must be
// sizeof - 1 so the terminating NUL is not written (a 13-byte magic would shift
// the header length by one and make the file unreadable by the python side).
char const kContainerMagic[] = "P2M4PARITY1\n";
size_t const kContainerMagicLen = sizeof(kContainerMagic) - 1;

struct Container {
  Kv header;
  std::vector<std::pair<std::string, std::vector<uint8_t>>> buffers;

  void add(std::string const& name, char const* dtype, std::vector<int64_t> const& shape,
           void const* data, size_t bytes) {
    std::vector<uint8_t> b(bytes);
    if (bytes) std::memcpy(b.data(), data, bytes);
    addOwned(name, dtype, shape, std::move(b));
  }
  void addOwned(std::string const& name, char const* dtype, std::vector<int64_t> const& shape,
                std::vector<uint8_t>&& data) {
    header.setInt("buffer." + name + ".offset", 0);
    header.set("buffer." + name + ".dtype", dtype);
    header.set("buffer." + name + ".shape", Kv::shapeToString(shape));
    header.setInt("buffer." + name + ".bytes", static_cast<int64_t>(data.size()));
    header.set("buffer." + name + ".sha256", sha256Hex(data.data(), data.size()));
    header.setInt("buffer." + name + ".index", static_cast<int64_t>(buffers.size()));
    buffers.push_back({name, std::move(data)});
  }
  bool write(std::string const& path) {
    size_t off = 0;
    for (auto const& b : buffers) {
      header.setInt("buffer." + b.first + ".offset", static_cast<int64_t>(off));
      off += b.second.size();
    }
    std::string text;
    text += "# P2-M4 parity container. key=value; offsets are into the payload.\n";
    for (auto const& it : header.items) text += it.first + " = " + it.second + "\n";
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    std::fwrite(kContainerMagic, 1, kContainerMagicLen, f);
    uint32_t const n = static_cast<uint32_t>(text.size());
    uint8_t len[4] = {static_cast<uint8_t>(n), static_cast<uint8_t>(n >> 8),
                      static_cast<uint8_t>(n >> 16), static_cast<uint8_t>(n >> 24)};
    std::fwrite(len, 1, 4, f);
    std::fwrite(text.data(), 1, text.size(), f);
    for (auto const& b : buffers) {
      if (!b.second.empty()) std::fwrite(b.second.data(), 1, b.second.size(), f);
    }
    std::fclose(f);
    return true;
  }
};

// ---- dump: host only ------------------------------------------------------
// A token's top-k experts, rebuilt from the plan (each token appears once per
// expert, and within an expert the padded rows are in ascending token order).
void buildTopkIds(Operands* o) {
  o->topkIds.assign(static_cast<size_t>(o->tokens * o->topK), -1);
  std::vector<std::vector<int32_t>> perToken(static_cast<size_t>(o->tokens));
  for (int64_t r = 0; r < static_cast<int64_t>(o->plan.routeMap.size()); ++r) {
    if (!o->plan.realRow[static_cast<size_t>(r)]) continue;
    int64_t const e = o->plan.ctaBatch[static_cast<size_t>(r / o->tileN)];
    int64_t const t = o->plan.routeMap[static_cast<size_t>(r)];
    perToken[static_cast<size_t>(t)].push_back(static_cast<int32_t>(e));
  }
  for (int64_t t = 0; t < o->tokens; ++t) {
    auto& v = perToken[static_cast<size_t>(t)];
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    for (size_t k = 0; k < v.size() && static_cast<int64_t>(k) < o->topK; ++k) {
      o->topkIds[static_cast<size_t>(t * o->topK + static_cast<int64_t>(k))] = v[k];
    }
  }
  o->topkWeights.assign(static_cast<size_t>(o->tokens * o->topK), 0.25f);
  for (int64_t idx = 0; idx < o->tokens * o->topK; ++idx) {
    o->topkWeights[static_cast<size_t>(idx)] =
        0.25f + 0.5f * static_cast<float>((static_cast<uint32_t>(idx) * 2654435761u) % 1000u) /
                    1000.0f;
  }
}

int dumpMode(LaunchOpts const& opt) {
  std::string const dir = opt.parityDumpDir;
  if (dir.empty()) {
    std::printf("--parity-dump needs <dir>\n");
    return 2;
  }
  int32_t const tileN = tileNOf(kCases[0]);
  if (tileN <= 0) {
    std::printf("  [FAIL] no tileN for the pinned GEMM1 cubin\n");
    ++g_failures;
    return 1;
  }
  RoutingPlan const plan = makePlan(opt, tileN);
  printPlan(plan, opt);
  checkPlan(plan);

  Operands op;
  op.tokens = opt.numTokens;
  op.topK = plan.topK;
  op.experts = opt.experts;
  op.tileN = tileN;
  op.hidden = kHidden;
  op.inter = kIntermediate;
  op.maxCtas = plan.maxCtas;
  op.paddedTokens = plan.paddedTokens;
  op.numNonExitingCtas = plan.numNonExitingCtas;
  op.rowsBuf = plan.bufTokens;
  op.slack = opt.slack;
  op.plan = plan;
  op.clampLimit.assign(static_cast<size_t>(opt.experts), 10.0f);
  op.alpha.assign(static_cast<size_t>(opt.experts), 1.0f);
  op.beta.assign(static_cast<size_t>(opt.experts), 0.0f);

  // Our own M3 layer builds the activations and their scales, through exactly
  // the code path --quant emitted uses.
  Emitted const em1 = emitCase(kCases[0], plan, true, opt, "parity/gemm1");
  op.hiddenStates = em1.values;
  op.hiddenStatesScale = em1.sfBLinear;
  op.sfA1 = em1.sfA;
  op.sfA1Linear = em1.wSfLinear;
  op.w1.assign(static_cast<size_t>(op.bytesA1()), kW1Fill);
  buildSelectionWeights(op.experts, op.m2(), op.inter, &op.w2);
  {
    // GEMM2's weight scales: a constant map, so the R128c4 physical order is
    // irrelevant and the same bytes come out of any layout.
    int64_t const rows = op.experts * op.m2();
    std::vector<uint8_t> const wlin(static_cast<size_t>(rows * op.nbK2()), kSfA2Fill);
    op.sfA2 = p2m3::sf_emit(p2m3::SfLayout::R128c4, wlin.data(), rows, op.inter);
  }
  op.routeMap = plan.routeMap;
  op.ctaBatch = plan.ctaBatch;
  op.ctaMnLimit = plan.ctaMnLimit;
  buildTopkIds(&op);
  int64_t bad = 0;
  for (int64_t t = 0; t < op.tokens; ++t) {
    for (int64_t k = 0; k < op.topK; ++k) {
      int32_t const e = op.topkIds[static_cast<size_t>(t * op.topK + k)];
      if (e < 0 || e >= op.experts) ++bad;
    }
  }
  check(bad == 0, "topk_ids rebuilt from the plan", fmt("(%lld bad)", static_cast<long long>(bad)));

  Kv kv;
  kv.set("format", "p2m4-parity-dump-1");
  kv.set("tool", "p2-m2-trtllm-bmm-abi --parity-dump");
  kv.set("route", opt.syntheticRoute ? "synthetic-M2" : "real-topk");
  kv.setInt("tokens", op.tokens);
  kv.setInt("top_k", op.topK);
  kv.setInt("experts", op.experts);
  kv.setInt("tile_n", op.tileN);
  kv.setInt("slack", op.slack);
  kv.setInt("hidden", op.hidden);
  kv.setInt("intermediate", op.inter);
  kv.setInt("m1", op.m1());
  kv.setInt("k1", op.hidden);
  kv.setInt("m2", op.m2());
  kv.setInt("k2", op.inter);
  kv.setInt("pairs", plan.pairs);
  kv.setInt("padded_tokens", op.paddedTokens);
  kv.setInt("num_non_exiting_ctas", op.numNonExitingCtas);
  kv.setInt("max_ctas", op.maxCtas);
  kv.setInt("rows_buf", op.rowsBuf);
  kv.set("clamp_limit", Kv::floatsToString(op.clampLimit));
  kv.set("gated_act_alpha", Kv::floatsToString(op.alpha));
  kv.set("gated_act_beta", Kv::floatsToString(op.beta));
  kv.set("sf_a1_layout", "r128c4");
  kv.set("sf_b1_layout", "linear");
  kv.set("sf_c1_layout", "r8c4");
  kv.set("sf_a2_layout", "r128c4");
  kv.set("c1_dtype", "e4m3");
  kv.set("c2_dtype", "bfloat16");
  kv.set("gemm1_cubin", kCases[0].fileName);
  kv.set("gemm2_cubin", kCases[1].fileName);
  {
    auto bmmInfo = btg::BatchedGemmInterface();
    for (size_t i = 0; i < bmmInfo.getNumBatchedGemmConfigs(); ++i) {
      auto const* cfgs = bmmInfo.getBatchedGemmConfigs();
      if (cfgs[i].mFunctionName == nullptr) continue;
      std::string const fn = cfgs[i].mFunctionName;
      if (fn == functionNameOf(kCases[0].fileName)) {
        kv.setInt("gemm1_config_index", static_cast<int64_t>(i));
      }
      if (fn == functionNameOf(kCases[1].fileName)) {
        kv.setInt("gemm2_config_index", static_cast<int64_t>(i));
      }
    }
    std::printf("  P2M4_CONFIG gemm1_index=%lld gemm2_index=%lld tile_n=%d\n",
                static_cast<long long>(kv.asInt("gemm1_config_index", -1)),
                static_cast<long long>(kv.asInt("gemm2_config_index", -1)),
                static_cast<int>(tileN));
  }

  bool ok = true;
  // A buffer with a documented fill rule is NOT written: both readers
  // materialize it from the rule and compare the sha256 of the materialized
  // bytes, which is the same guarantee without 264 MiB of scratch per run.
  auto writeOne = [&](FileSpec const& fs, void const* data, size_t bytes) {
    std::string const path = dir + "/" + fs.name;
    if (fs.fill[0] == '\0') {
      ok = ok && writeBytes(path, data, bytes);
    }
    kv.setInt(std::string("file.") + fs.name + ".bytes", static_cast<int64_t>(bytes));
    kv.set(std::string("file.") + fs.name + ".dtype", fs.dtype);
    kv.set(std::string("file.") + fs.name + ".shape", Kv::shapeToString(fs.shape));
    kv.set(std::string("file.") + fs.name + ".role", fs.role);
    if (fs.fill[0] != '\0') kv.set(std::string("file.") + fs.name + ".fill", fs.fill);
    std::string const sha = sha256Hex(data, bytes);
    kv.set(std::string("file.") + fs.name + ".sha256", sha);
    if (fs.fill[0] != '\0') {
      std::printf("  P2M4_DUMP_FILL name=%s fill=%s bytes=%zu sha256=%s\n", fs.name, fs.fill, bytes,
                  sha.c_str());
    } else {
      std::printf("  P2M4_DUMP_FILE name=%s bytes=%zu sha256=%s\n", fs.name, bytes, sha.c_str());
    }
  };
  auto bytesOf = [&](char const* name) -> std::pair<void const*, size_t> {
    std::string const n = name;
    if (n == kFnHiddenStates) return {op.hiddenStates.data(), op.hiddenStates.size()};
    if (n == kFnHiddenStatesScale) return {op.hiddenStatesScale.data(), op.hiddenStatesScale.size()};
    if (n == kFnW1) return {op.w1.data(), op.w1.size()};
    if (n == kFnSfA1) return {op.sfA1.data(), op.sfA1.size()};
    if (n == kFnSfA1Linear) return {op.sfA1Linear.data(), op.sfA1Linear.size()};
    if (n == kFnW2) return {op.w2.data(), op.w2.size()};
    if (n == kFnSfA2) return {op.sfA2.data(), op.sfA2.size()};
    if (n == kFnRoute) return {op.routeMap.data(), op.routeMap.size() * sizeof(int32_t)};
    if (n == kFnCtaBatch) return {op.ctaBatch.data(), op.ctaBatch.size() * sizeof(int32_t)};
    if (n == kFnCtaMnLimit) return {op.ctaMnLimit.data(), op.ctaMnLimit.size() * sizeof(int32_t)};
    if (n == kFnTopkIds) return {op.topkIds.data(), op.topkIds.size() * sizeof(int32_t)};
    if (n == kFnTopkWeights) return {op.topkWeights.data(), op.topkWeights.size() * sizeof(float)};
    return {nullptr, 0};
  };
  std::vector<FileSpec> const specs = fileSpecs(op);
  for (FileSpec const& fs : specs) {
    auto const p = bytesOf(fs.name);
    writeOne(fs, p.first, p.second);
  }
  ok = ok && kv.writeTo(dir + "/manifest.txt");
  if (!ok) {
    std::printf("  [FAIL] could not write the parity dump into %s\n", dir.c_str());
    ++g_failures;
    return 1;
  }
  std::printf(
      "P2M4_DUMP dir=%s files=%zu tokens=%lld top_k=%lld experts=%lld tile_n=%lld rows_buf=%lld "
      "padded_tokens=%lld max_ctas=%lld failures=%d\n",
      dir.c_str(), specs.size(), static_cast<long long>(op.tokens),
      static_cast<long long>(op.topK), static_cast<long long>(op.experts),
      static_cast<long long>(op.tileN), static_cast<long long>(op.rowsBuf),
      static_cast<long long>(op.paddedTokens), static_cast<long long>(op.maxCtas), g_failures);
  return g_failures == 0 ? 0 : 1;
}

// ---- load: verify every sha256, then rebuild the operands ------------------
int loadOperands(std::string const& dir, Operands* o, Kv* manifest) {
  if (!manifest->readFrom(dir + "/manifest.txt")) {
    std::printf("  [FAIL] missing %s/manifest.txt\n", dir.c_str());
    return 1;
  }
  check(manifest->get("format") == "p2m4-parity-dump-1", "manifest format is p2m4-parity-dump-1",
        manifest->get("format"));
  o->tokens = manifest->asInt("tokens", 0);
  o->topK = manifest->asInt("top_k", 0);
  o->experts = manifest->asInt("experts", 0);
  o->tileN = manifest->asInt("tile_n", 0);
  o->slack = manifest->asInt("slack", 8);
  o->hidden = manifest->asInt("hidden", 0);
  o->inter = manifest->asInt("intermediate", 0);
  o->paddedTokens = manifest->asInt("padded_tokens", 0);
  o->numNonExitingCtas = manifest->asInt("num_non_exiting_ctas", 0);
  o->maxCtas = manifest->asInt("max_ctas", 0);
  o->rowsBuf = manifest->asInt("rows_buf", 0);
  o->clampLimit = manifest->asFloats("clamp_limit");
  o->alpha = manifest->asFloats("gated_act_alpha");
  o->beta = manifest->asFloats("gated_act_beta");
  if (o->tokens <= 0 || o->hidden <= 0 || o->inter <= 0 || o->rowsBuf <= 0 || o->maxCtas <= 0) {
    std::printf("  [FAIL] manifest is missing its shape fields\n");
    return 1;
  }

  int bad = 0;
  auto load = [&](char const* name, std::vector<uint8_t>* dst) {
    std::string const key = std::string("file.") + name + ".bytes";
    if (!manifest->has(key)) {
      std::printf("  [FAIL] manifest has no entry for %s\n", name);
      ++bad;
      return;
    }
    int64_t const want = manifest->asInt(key, -1);
    std::vector<uint8_t> buf;
    if (!readBytes(dir + "/" + name, &buf, want)) {
      std::printf("  [FAIL] %s: missing or %lld bytes expected, got a different size\n", name,
                  static_cast<long long>(want));
      ++bad;
      return;
    }
    std::string const sha = sha256Hex(buf.data(), buf.size());
    std::string const wantSha = manifest->get(std::string("file.") + name + ".sha256");
    if (sha != wantSha) {
      std::printf("  [FAIL] %s: sha256 %s != manifest %s\n", name, sha.c_str(), wantSha.c_str());
      ++bad;
    }
    *dst = std::move(buf);
  };
  load(kFnHiddenStates, &o->hiddenStates);
  load(kFnHiddenStatesScale, &o->hiddenStatesScale);
  load(kFnSfA1, &o->sfA1);
  load(kFnSfA1Linear, &o->sfA1Linear);
  load(kFnW2, &o->w2);
  // The two constant fills: materialize from the documented rule and check the
  // manifest's hash of the materialized bytes.
  auto fillCheck = [&](char const* name, uint8_t value, std::vector<uint8_t>* dst) {
    int64_t const want = manifest->asInt(std::string("file.") + name + ".bytes", -1);
    std::string const wantSha = manifest->get(std::string("file.") + name + ".sha256");
    std::string const rule = manifest->get(std::string("file.") + name + ".fill");
    if (want < 0 || rule.empty()) {
      std::printf("  [FAIL] %s: manifest has no fill rule\n", name);
      ++bad;
      return;
    }
    char const* expectRule = value == kW1Fill ? "0x11" : "127";
    if (rule != expectRule) {
      std::printf("  [FAIL] %s: fill rule '%s' is not '%s'\n", name, rule.c_str(), expectRule);
      ++bad;
    }
    dst->assign(static_cast<size_t>(want), value);
    std::string const sha = sha256Hex(dst->data(), dst->size());
    if (sha != wantSha) {
      std::printf("  [FAIL] %s: materialized fill sha256 %s != manifest %s\n", name, sha.c_str(),
                  wantSha.c_str());
      ++bad;
    }
  };
  // The constant buffers are represented as a fill rule, so they are
  // materialized from the rule and checked against the manifest's sha256 of the
  // materialized bytes instead of being read from a file.
  auto fillOrFile = [&](char const* name, std::vector<uint8_t>* dst) {
    std::string const rule = manifest->get(std::string("file.") + name + ".fill");
    if (rule.empty()) {
      load(name, dst);
      return;
    }
    uint8_t const value = static_cast<uint8_t>(std::strtol(rule.c_str(), nullptr, 0) & 0xFF);
    fillCheck(name, value, dst);
  };
  fillOrFile(kFnW1, &o->w1);
  fillOrFile(kFnSfA2, &o->sfA2);
  // A real file for the top-k ids and the routing maps.
  {
    std::vector<uint8_t> b;
    load(kFnRoute, &b);
    o->routeMap.assign(reinterpret_cast<int32_t const*>(b.data()),
                       reinterpret_cast<int32_t const*>(b.data()) + b.size() / sizeof(int32_t));
  }
  {
    std::vector<uint8_t> b;
    load(kFnCtaBatch, &b);
    o->ctaBatch.assign(reinterpret_cast<int32_t const*>(b.data()),
                       reinterpret_cast<int32_t const*>(b.data()) + b.size() / sizeof(int32_t));
  }
  {
    std::vector<uint8_t> b;
    load(kFnCtaMnLimit, &b);
    o->ctaMnLimit.assign(reinterpret_cast<int32_t const*>(b.data()),
                         reinterpret_cast<int32_t const*>(b.data()) + b.size() / sizeof(int32_t));
  }
  {
    std::vector<uint8_t> b;
    load(kFnTopkIds, &b);
    o->topkIds.assign(reinterpret_cast<int32_t const*>(b.data()),
                      reinterpret_cast<int32_t const*>(b.data()) + b.size() / sizeof(int32_t));
  }
  {
    std::vector<uint8_t> b;
    load(kFnTopkWeights, &b);
    o->topkWeights.assign(reinterpret_cast<float const*>(b.data()),
                          reinterpret_cast<float const*>(b.data()) + b.size() / sizeof(float));
  }
  // Rebuild the plan from the dumped maps and self-check it against the
  // manifest's scalars: the routing contract is part of the parity claim.
  RoutingPlan& p = o->plan;
  p.numTokens = o->tokens;
  p.topK = o->topK;
  p.experts = o->experts;
  p.tileN = o->tileN;
  p.pairs = static_cast<int32_t>(o->tokens * o->topK);
  p.maxCtas = static_cast<int32_t>(o->maxCtas);
  p.paddedTokens = static_cast<int32_t>(o->paddedTokens);
  p.numNonExitingCtas = static_cast<int32_t>(o->numNonExitingCtas);
  p.bufTokens = static_cast<int32_t>(o->rowsBuf);
  p.synthetic = false;
  p.routeMap = o->routeMap;
  p.ctaBatch = o->ctaBatch;
  p.ctaMnLimit = o->ctaMnLimit;
  p.realRow.assign(o->routeMap.size(), 0);
  // A padded row carries data when its row index is inside its expert's count.
  // ctaMnLimit already encodes exactly that, so realRow is derived from it.
  for (int32_t cta = 0; cta < p.numNonExitingCtas; ++cta) {
    int32_t const lo = cta * p.tileN;
    int32_t const hi = std::min(p.paddedTokens, p.ctaMnLimit[static_cast<size_t>(cta)]);
    for (int32_t r = lo; r < hi; ++r) p.realRow[static_cast<size_t>(r)] = 1;
  }
  p.counts.assign(static_cast<size_t>(p.experts), 0);
  for (int32_t cta = 0; cta < p.numNonExitingCtas; ++cta) {
    int32_t const lo = cta * p.tileN;
    int32_t const hi = std::min(p.paddedTokens, p.ctaMnLimit[static_cast<size_t>(cta)]);
    p.counts[static_cast<size_t>(p.ctaBatch[static_cast<size_t>(cta)])] += hi - lo;
  }
  int64_t realRows = 0;
  for (uint8_t v : p.realRow) realRows += v ? 1 : 0;
  check(realRows == p.pairs, "the dumped routing maps describe exactly pairs real rows",
        fmt("(%lld vs %d)", static_cast<long long>(realRows), p.pairs));
  checkPlan(p);
  std::printf(
      "P2M4_LOAD dir=%s tokens=%lld top_k=%lld experts=%lld tile_n=%lld rows_buf=%lld "
      "padded_tokens=%lld real_rows=%lld files_ok=%d\n",
      dir.c_str(), static_cast<long long>(o->tokens), static_cast<long long>(o->topK),
      static_cast<long long>(o->experts), static_cast<long long>(o->tileN),
      static_cast<long long>(o->rowsBuf), static_cast<long long>(o->paddedTokens),
      static_cast<long long>(realRows), bad == 0 ? 1 : 0);
  return bad == 0 ? 0 : 1;
}

// ---- the golden, under every candidate pairing ----------------------------
struct Golden {
  // [model][row * m2cols + m], real rows only (padding rows stay 0).
  std::vector<std::vector<float>> out;
  std::vector<std::vector<uint8_t>> codes;  // own sfC convention
  std::vector<std::vector<uint8_t>> sfc;    // R8c4, own convention
  std::vector<int64_t> sfExact, sfWithin1, sfTotal;  // sf byte vs the kernel's
  int64_t rows{0};
  double selfCheckMaxRel{0.0};
};

// The C scale byte from the epilogue PTX: the value scale is
// 2^floor(log2(amax)) * 2^-8, so the E8M0 byte is floor(log2(amax)) + 119.
int sfByteOf(double amax) {
  if (!(amax > 0.0)) return 0;
  int e2 = 0;
  std::frexp(amax, &e2);
  int b = (e2 - 1) + 119;
  if (b < 0) b = 0;
  if (b > 254) b = 254;
  return b;
}

bool computeGolden(Operands const& o, Golden* g) {
  int64_t const M1 = o.m1(), M2 = o.m2cols(), K = o.hidden, nb = o.nbK1();
  int64_t const rowsBuf = o.rowsBuf, tileN = o.tileN;
  int const nM = kNumPairingModels;
  size_t const cells = static_cast<size_t>(rowsBuf * M2);
  g->out.assign(nM, std::vector<float>(cells, 0.0f));
  g->codes.assign(nM, std::vector<uint8_t>(cells, 0));
  g->sfc.assign(nM, std::vector<uint8_t>(static_cast<size_t>(o.bytesSfC1()), 0));
  std::vector<double> Sb(static_cast<size_t>(nb));
  std::vector<double> V(static_cast<size_t>(M1));
  std::vector<double> gate(static_cast<size_t>(M2)), up(static_cast<size_t>(M2));
  int64_t realRows = 0;
  int64_t firstRealRow = -1;
  for (int64_t r = 0; r < rowsBuf; ++r) {
    if (!o.plan.realRow[static_cast<size_t>(r)]) continue;
    ++realRows;
    if (firstRealRow < 0) firstRealRow = r;
    int64_t const tok = o.plan.routeMap[static_cast<size_t>(r)];
    int64_t const e = o.plan.ctaBatch[static_cast<size_t>(r / tileN)];
    // Sb[blk] = sum of the dequantized activations of this 32-element block.
    for (int64_t blk = 0; blk < nb; ++blk) {
      double s = 0.0;
      for (int64_t i = 0; i < p2m3::kSfBlock; ++i) {
        s += static_cast<double>(
            p2m3::e4m3_to_f32_host(o.hiddenStates[static_cast<size_t>(tok * K + blk * 32 + i)]));
      }
      Sb[static_cast<size_t>(blk)] =
          s * static_cast<double>(p2m3::e8m0_byte_to_scale(
                  o.hiddenStatesScale[static_cast<size_t>(tok * nb + blk)]));
    }
    // V[p] = gate/up value of physical weight row p (A nibble = 0.5 everywhere).
    for (int64_t p = 0; p < M1; ++p) {
      int64_t const row = e * M1 + p;
      double acc = 0.0;
      for (int64_t blk = 0; blk < nb; ++blk) {
        int64_t const off = p2m3::sf_offset(p2m3::SfLayout::R128c4, row, blk, o.experts * M1, K);
        acc += static_cast<double>(p2m3::e8m0_byte_to_scale(o.sfA1[static_cast<size_t>(off)])) *
               Sb[static_cast<size_t>(blk)];
      }
      V[static_cast<size_t>(p)] = 0.5 * acc;
    }
    for (int mi = 0; mi < nM; ++mi) {
      for (int64_t m = 0; m < M2; ++m) {
        int64_t gr = 0, ur = 0;
        pairingRows(mi, m, M2, &gr, &ur);
        gate[static_cast<size_t>(m)] = V[static_cast<size_t>(gr)];
        up[static_cast<size_t>(m)] = V[static_cast<size_t>(ur)];
        g->out[static_cast<size_t>(mi)][static_cast<size_t>(r * M2 + m)] =
            static_cast<float>(gemm1Act(gate[static_cast<size_t>(m)], up[static_cast<size_t>(m)]));
      }
      for (int64_t cb = 0; cb < M2 / p2m3::kSfBlock; ++cb) {
        double amax = 0.0;
        for (int i = 0; i < p2m3::kSfBlock; ++i) {
          amax = std::max(amax, std::fabs(
                                    static_cast<double>(g->out[static_cast<size_t>(mi)]
                                                               [static_cast<size_t>(r * M2 + cb * 32 + i)])));
        }
        int const byte = sfByteOf(amax);
        double const scale = byte == 0 ? 0.0 : static_cast<double>(p2m3::e8m0_byte_to_scale(byte));
        int64_t const off = p2m3::sf_offset(p2m3::SfLayout::R8c4, r, cb, rowsBuf, M2);
        g->sfc[static_cast<size_t>(mi)][static_cast<size_t>(off)] = static_cast<uint8_t>(byte);
        for (int i = 0; i < p2m3::kSfBlock; ++i) {
          uint8_t const code =
              scale > 0.0
                  ? p2m3::e4m3_from_f32(static_cast<float>(
                        static_cast<double>(g->out[static_cast<size_t>(mi)][static_cast<size_t>(r * M2 + cb * 32 + i)]) /
                        scale))
                  : 0;
          g->codes[static_cast<size_t>(mi)][static_cast<size_t>(r * M2 + cb * 32 + i)] = code;
        }
      }
    }
  }
  g->rows = realRows;
  // Self-check: the block-summed V[] above is a factorisation of
  //   V[p] = 0.5 * sum_k 2^(sA[p,k/32]-127) * B[tok,k]
  // (A is constant inside a 32-block). Recompute one sampled row the naive way,
  // per k, and report the worst relative difference: this is what protects every
  // golden number below from a factorisation bug.
  {
    double worst = 0.0;
    int64_t const r = firstRealRow;
    if (r >= 0) {
      int64_t const tok = o.plan.routeMap[static_cast<size_t>(r)];
      int64_t const e = o.plan.ctaBatch[static_cast<size_t>(r / tileN)];
      for (int probe = 0; probe < 4; ++probe) {
        int64_t const m = (M2 / 4) * probe;
        for (int half = 0; half < 2; ++half) {
          int64_t gr = 0, ur = 0;
          pairingRows(0, m, M2, &gr, &ur);
          int64_t const p = half == 0 ? gr : ur;
          double acc = 0.0;
          for (int64_t k = 0; k < K; ++k) {
            int64_t const blk = k / p2m3::kSfBlock;
            int64_t const offA =
                p2m3::sf_offset(p2m3::SfLayout::R128c4, e * M1 + p, blk, o.experts * M1, K);
            double const a =
                0.5 * static_cast<double>(p2m3::e8m0_byte_to_scale(o.sfA1[static_cast<size_t>(offA)]));
            double const b =
                static_cast<double>(
                    p2m3::e4m3_to_f32_host(o.hiddenStates[static_cast<size_t>(tok * K + k)])) *
                static_cast<double>(p2m3::e8m0_byte_to_scale(
                    o.hiddenStatesScale[static_cast<size_t>(tok * nb + blk)]));
            acc += a * b;
          }
          // Recompute V the same way for this row is not needed: V was filled
          // above, but it belongs to the last row of the loop, so redo the
          // factorised form here for the sampled row.
          double fac = 0.0;
          for (int64_t blk = 0; blk < nb; ++blk) {
            double s = 0.0;
            for (int64_t i = 0; i < p2m3::kSfBlock; ++i) {
              s += static_cast<double>(p2m3::e4m3_to_f32_host(
                  o.hiddenStates[static_cast<size_t>(tok * K + blk * 32 + i)]));
            }
            double const sb = s * static_cast<double>(p2m3::e8m0_byte_to_scale(
                                      o.hiddenStatesScale[static_cast<size_t>(tok * nb + blk)]));
            int64_t const offA =
                p2m3::sf_offset(p2m3::SfLayout::R128c4, e * M1 + p, blk, o.experts * M1, K);
            fac += static_cast<double>(p2m3::e8m0_byte_to_scale(o.sfA1[static_cast<size_t>(offA)])) * sb;
          }
          fac *= 0.5;
          double const den = std::max(1e-30, std::fabs(acc));
          worst = std::max(worst, std::fabs(acc - fac) / den);
        }
      }
    }
    g->selfCheckMaxRel = worst;
    check(worst < 1e-5, "the block-summed golden equals the per-k sum on a sampled row",
          fmt("(max_rel=%.3g)", worst));
  }
  // Statistics that need the kernel's own C/SfC are filled in after the launch.
  g->sfExact.assign(nM, 0);
  g->sfWithin1.assign(nM, 0);
  g->sfTotal.assign(nM, 0);
  return true;
}

// ---- the device half -----------------------------------------------------
struct ChainResult {
  bool ran{false};
  std::vector<uint8_t> c1, sfc1, c2;
  int64_t identityExact{0}, identitySwapExact{0}, identityTotal{0};
  int64_t c1NonZero{0}, c1Cells{0};
  int c1Min{255}, c1Max{0};
  int64_t c2NonZero{0}, c2Cells{0};
};

int32_t configIndexFor(std::string const& fn) {
  auto bmm = btg::BatchedGemmInterface();
  auto const* cfgs = bmm.getBatchedGemmConfigs();
  for (size_t i = 0; i < bmm.getNumBatchedGemmConfigs(); ++i) {
    if (cfgs[i].mFunctionName != nullptr && fn == cfgs[i].mFunctionName) return static_cast<int32_t>(i);
  }
  return -1;
}

void fillProblem(btg::BatchedGemmData* d, Operands const& o, int64_t M, int64_t K) {
  d->mProblemDimensions.mNumBatches = static_cast<int32_t>(o.experts);
  d->mProblemDimensions.mNumTokens = static_cast<int32_t>(o.tokens);
  d->mProblemDimensions.mBatchM = false;  // transposeMmaOutput
  d->mProblemDimensions.mBatchedN = std::vector<int32_t>{};
  d->mProblemDimensions.mM = static_cast<int32_t>(M);
  d->mProblemDimensions.mN = static_cast<int32_t>(o.tokens);
  d->mProblemDimensions.mK = static_cast<int32_t>(K);
  d->mProblemDimensions.mValidM = static_cast<int32_t>(M);
  d->mProblemDimensions.mValidN = static_cast<int32_t>(o.tokens);
  d->mProblemDimensions.mValidK = static_cast<int32_t>(K);
  d->mProblemDimensions.mMaxNumCtasInTokenDim = static_cast<int32_t>(o.maxCtas);
}

int chainLaunch(Operands const& o, ChainResult* res) {
  CUresult const r0 = cuInit(0);
  if (r0 != CUDA_SUCCESS) {
    std::printf("  [FAIL] cuInit: %s\n", cuStr(r0));
    return 1;
  }
  CUdevice cd;
  cuDeviceGet(&cd, 0);
  int smCount = 0;
  cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cd);
  CUcontext ctx;
  if (cuDevicePrimaryCtxRetain(&ctx, cd) != CUDA_SUCCESS) {
    std::printf("  [FAIL] cuDevicePrimaryCtxRetain\n");
    return 1;
  }
  if (cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
    std::printf("  [FAIL] cuCtxSetCurrent\n");
    return 1;
  }
  std::printf("== parity chain on device: SMs=%d ==\n", smCount);

  auto bmm = btg::BatchedGemmInterface();
  auto const* cfgs = bmm.getBatchedGemmConfigs();
  int32_t const idx1 = configIndexFor(functionNameOf(kCases[0].fileName));
  int32_t const idx2 = configIndexFor(functionNameOf(kCases[1].fileName));
  check(idx1 >= 0 && idx2 >= 0, "both pinned cubins are in the config table",
        fmt("(gemm1=%d gemm2=%d)", idx1, idx2));
  if (idx1 < 0 || idx2 < 0) {
    cuDevicePrimaryCtxRelease(cd);
    return 1;
  }
  auto const& cfg1 = cfgs[idx1];
  auto const& cfg2 = cfgs[idx2];
  // The dump declares the token tile the routing plan was built with; the
  // cubins are the pinned ones, so a mismatch means the manifest and the binary
  // are from different builds and nothing below would mean anything.
  check(cfg1.mOptions.mTileN == o.tileN, "the dumped tile_n matches the pinned GEMM1 cubin",
        fmt("(%d vs %d)", cfg1.mOptions.mTileN, static_cast<int>(o.tileN)));
  check(cfg2.mOptions.mTileN == o.tileN, "the dumped tile_n matches the pinned GEMM2 cubin",
        fmt("(%d vs %d)", cfg2.mOptions.mTileN, static_cast<int>(o.tileN)));
  if (cfg1.mOptions.mTileN != o.tileN || cfg2.mOptions.mTileN != o.tileN) {
    cuDevicePrimaryCtxRelease(cd);
    return 1;
  }

  // ---------------- GEMM1: activations x gate|up, swiGlu fused ------------
  btg::BatchedGemmData d1{};
  fillProblem(&d1, o, o.m1(), o.hidden);
  size_t const ws1 = bmm.getWorkspaceSizeInBytes(cfg1, d1);
  DevBuf dA1 = devBuf("parity.A1", static_cast<size_t>(o.bytesA1()));
  DevBuf dSfA1 = devBuf("parity.SfA1", o.sfA1.size());
  DevBuf dB1 = devBuf("parity.B1", static_cast<size_t>(o.bytesB1()));
  DevBuf dSfB1 = devBuf("parity.SfB1", o.hiddenStatesScale.size());
  DevBuf dC1 = devBuf("parity.C1", static_cast<size_t>(o.bytesC1()));
  DevBuf dSfC1 = devBuf("parity.SfC1", static_cast<size_t>(o.bytesSfC1()));
  DevBuf dWs1 = devBuf("parity.ws1", ws1 ? ws1 : 4);
  DevBuf dTotal = devBuf("parity.totalNumPaddedTokens", sizeof(int32_t));
  DevBuf dNonExit = devBuf("parity.numNonExitingCtas", sizeof(int32_t));
  DevBuf dBatch = devBuf("parity.ctaIdxXyToBatchIdx",
                         static_cast<size_t>(o.maxCtas + o.slack) * sizeof(int32_t));
  DevBuf dMnLimit = devBuf("parity.ctaIdxXyToMnLimit",
                           static_cast<size_t>(o.maxCtas + o.slack) * sizeof(int32_t));
  DevBuf dRoute = devBuf("parity.routeMap",
                         (o.routeMap.size() + static_cast<size_t>(o.slack)) * sizeof(int32_t));
  DevBuf dClamp = devBuf("parity.clampLimit", o.clampLimit.size() * sizeof(float));
  DevBuf dAlpha = devBuf("parity.gatedActAlpha", o.alpha.size() * sizeof(float));
  DevBuf dBeta = devBuf("parity.gatedActBeta", o.beta.size() * sizeof(float));
  DevBuf dActScale = devBuf("parity.scaleAct", o.alpha.size() * sizeof(float));
  DevBuf dGateScale = devBuf("parity.scaleGate", o.alpha.size() * sizeof(float));
  DevBuf dScaleC = devBuf("parity.scaleC", sizeof(float));
  bool const alloc1 = dA1.p && dSfA1.p && dB1.p && dSfB1.p && dC1.p && dSfC1.p && dTotal.p &&
                      dNonExit.p && dBatch.p && dMnLimit.p && dRoute.p && dClamp.p && dAlpha.p &&
                      dBeta.p && dActScale.p && dGateScale.p && dScaleC.p;
  check(alloc1, "GEMM1 device buffers allocated");
  if (!alloc1) {
    cuDevicePrimaryCtxRelease(cd);
    return 1;
  }
  upload(dA1, o.w1.data(), o.w1.size());
  upload(dSfA1, o.sfA1.data(), o.sfA1.size());
  upload(dB1, o.hiddenStates.data(), o.hiddenStates.size());
  upload(dSfB1, o.hiddenStatesScale.data(), o.hiddenStatesScale.size());
  cudaMemset(dC1.p, 0, static_cast<size_t>(o.bytesC1()));
  cudaMemset(dSfC1.p, 0xAA, static_cast<size_t>(o.bytesSfC1()));
  {
    std::vector<int32_t> hTotal(1, static_cast<int32_t>(o.paddedTokens));
    std::vector<int32_t> hNonExit(1, static_cast<int32_t>(o.numNonExitingCtas));
    upload(dTotal, hTotal.data(), sizeof(int32_t));
    upload(dNonExit, hNonExit.data(), sizeof(int32_t));
    upload(dBatch, o.ctaBatch.data(), o.ctaBatch.size() * sizeof(int32_t));
    upload(dMnLimit, o.ctaMnLimit.data(), o.ctaMnLimit.size() * sizeof(int32_t));
    upload(dRoute, o.routeMap.data(), o.routeMap.size() * sizeof(int32_t));
  }
  fillFloats(dClamp, 10.0f, static_cast<size_t>(o.experts));
  fillFloats(dAlpha, 1.0f, static_cast<size_t>(o.experts));
  fillFloats(dBeta, 0.0f, static_cast<size_t>(o.experts));
  fillFloats(dActScale, 1.0f, static_cast<size_t>(o.experts));
  fillFloats(dGateScale, 1.0f, static_cast<size_t>(o.experts));
  fillFloats(dScaleC, 1.0f, 1);
  if (!o.clampLimit.empty()) {
    cudaMemcpy(dClamp.p, o.clampLimit.data(), o.clampLimit.size() * sizeof(float),
               cudaMemcpyHostToDevice);
  }
  if (!o.alpha.empty()) {
    cudaMemcpy(dAlpha.p, o.alpha.data(), o.alpha.size() * sizeof(float), cudaMemcpyHostToDevice);
  }
  if (!o.beta.empty()) {
    cudaMemcpy(dBeta.p, o.beta.data(), o.beta.size() * sizeof(float), cudaMemcpyHostToDevice);
  }
  btg::BatchedGemmData& d1in = d1;
  d1in.mInputBuffers.mPtrA = dA1.p;
  d1in.mInputBuffers.mPtrSfA = dSfA1.p;
  d1in.mInputBuffers.mPtrB = dB1.p;
  d1in.mInputBuffers.mPtrSfB = dSfB1.p;
  d1in.mInputBuffers.mPtrBias = nullptr;
  d1in.mInputBuffers.mPtrPermutedIdxToBiasRowIdx = nullptr;
  d1in.mInputBuffers.mPtrScaleC = static_cast<float const*>(dScaleC.p);
  d1in.mInputBuffers.mPtrScaleAct = static_cast<float const*>(dActScale.p);
  d1in.mInputBuffers.mPtrScaleGate = static_cast<float const*>(dGateScale.p);
  d1in.mInputBuffers.mPtrClampLimit = static_cast<float const*>(dClamp.p);
  d1in.mInputBuffers.mPtrGatedActAlpha = static_cast<float const*>(dAlpha.p);
  d1in.mInputBuffers.mPtrGatedActBeta = static_cast<float const*>(dBeta.p);
  d1in.mInputBuffers.mPtrPerTokenSfA = nullptr;
  d1in.mInputBuffers.mPtrPerTokenSfB = nullptr;
  d1in.mInputBuffers.mPtrRouteMap = static_cast<int32_t const*>(dRoute.p);
  d1in.mInputBuffers.mPtrTotalNumPaddedTokens = static_cast<int32_t const*>(dTotal.p);
  d1in.mInputBuffers.mPtrNumNonExitingCtas = static_cast<int32_t const*>(dNonExit.p);
  d1in.mInputBuffers.mPtrCtaIdxXyToBatchIdx = static_cast<int32_t const*>(dBatch.p);
  d1in.mInputBuffers.mPtrCtaIdxXyToMnLimit = static_cast<int32_t const*>(dMnLimit.p);
  d1in.mOutputBuffers.mPtrC = dC1.p;
  d1in.mOutputBuffers.mPtrSfC = dSfC1.p;
  {
    std::vector<int32_t> const grid = bmm.getLaunchGrid(
        bmm.getOptionsFromConfigAndData(cfg1, d1in), o.maxCtas, smCount);
    btg::BatchedGemmInterface::ModuleCache cache;
    auto const err = bmm.run(cfg1, dWs1.p, d1in, nullptr, smCount, false, nullptr, cache);
    cudaError_t const ce = cudaDeviceSynchronize();
    std::printf("  P2M4_GEMM1 grid=(%d,%d) block=%u smem=%u err=%d sync=%s\n",
                grid.size() > 0 ? grid[0] : 0, grid.size() > 1 ? grid[1] : 0, cfg1.mNumThreadsPerCTA,
                cfg1.mSharedMemSize, err, cudaGetErrorName(ce));
    check(err == 0, "GEMM1 run returned 0", fmt("(%d)", err));
    check(ce == cudaSuccess, "GEMM1 stream synchronised cleanly", cudaGetErrorName(ce));
    if (err != 0 || ce != cudaSuccess) {
      cuDevicePrimaryCtxRelease(cd);
      return 1;
    }
  }
  res->c1.resize(static_cast<size_t>(o.bytesC1()), 0);
  res->sfc1.resize(static_cast<size_t>(o.bytesSfC1()), 0);
  cudaMemcpy(res->c1.data(), dC1.p, res->c1.size(), cudaMemcpyDeviceToHost);
  cudaMemcpy(res->sfc1.data(), dSfC1.p, res->sfc1.size(), cudaMemcpyDeviceToHost);

  // ---------------- GEMM2: chained on GEMM1's own C and SfC --------------
  btg::BatchedGemmData d2{};
  fillProblem(&d2, o, o.m2(), o.inter);
  size_t const ws2 = bmm.getWorkspaceSizeInBytes(cfg2, d2);
  DevBuf dA2 = devBuf("parity.A2", static_cast<size_t>(o.bytesA2()));
  DevBuf dSfA2 = devBuf("parity.SfA2", o.sfA2.size());
  DevBuf dC2 = devBuf("parity.C2", static_cast<size_t>(o.bytesC2()));
  DevBuf dWs2 = devBuf("parity.ws2", ws2 ? ws2 : 4);
  DevBuf dTotal2 = devBuf("parity.totalNumPaddedTokens2", sizeof(int32_t));
  DevBuf dNonExit2 = devBuf("parity.numNonExitingCtas2", sizeof(int32_t));
  DevBuf dBatch2 = devBuf("parity.ctaIdxXyToBatchIdx2",
                          static_cast<size_t>(o.maxCtas + o.slack) * sizeof(int32_t));
  DevBuf dMnLimit2 = devBuf("parity.ctaIdxXyToMnLimit2",
                            static_cast<size_t>(o.maxCtas + o.slack) * sizeof(int32_t));
  DevBuf dScaleC2 = devBuf("parity.scaleC2", sizeof(float));
  bool const alloc2 = dA2.p && dSfA2.p && dC2.p && dTotal2.p && dNonExit2.p && dBatch2.p &&
                      dMnLimit2.p && dScaleC2.p;
  check(alloc2, "GEMM2 device buffers allocated");
  if (!alloc2) {
    cuDevicePrimaryCtxRelease(cd);
    return 1;
  }
  upload(dA2, o.w2.data(), o.w2.size());
  upload(dSfA2, o.sfA2.data(), o.sfA2.size());
  cudaMemset(dC2.p, 0, static_cast<size_t>(o.bytesC2()));
  {
    std::vector<int32_t> hTotal(1, static_cast<int32_t>(o.paddedTokens));
    std::vector<int32_t> hNonExit(1, static_cast<int32_t>(o.numNonExitingCtas));
    upload(dTotal2, hTotal.data(), sizeof(int32_t));
    upload(dNonExit2, hNonExit.data(), sizeof(int32_t));
    upload(dBatch2, o.ctaBatch.data(), o.ctaBatch.size() * sizeof(int32_t));
    upload(dMnLimit2, o.ctaMnLimit.data(), o.ctaMnLimit.size() * sizeof(int32_t));
  }
  fillFloats(dScaleC2, 1.0f, 1);
  btg::BatchedGemmData& d2in = d2;
  d2in.mInputBuffers.mPtrA = dA2.p;
  d2in.mInputBuffers.mPtrSfA = dSfA2.p;
  // The chain: GEMM1's C is GEMM2's B, and GEMM1's R8c4 SfC is GEMM2's SfB.
  d2in.mInputBuffers.mPtrB = dC1.p;
  d2in.mInputBuffers.mPtrSfB = dSfC1.p;
  d2in.mInputBuffers.mPtrBias = nullptr;
  d2in.mInputBuffers.mPtrPermutedIdxToBiasRowIdx = nullptr;
  d2in.mInputBuffers.mPtrScaleC = static_cast<float const*>(dScaleC2.p);
  d2in.mInputBuffers.mPtrScaleAct = nullptr;
  d2in.mInputBuffers.mPtrScaleGate = nullptr;
  d2in.mInputBuffers.mPtrClampLimit = nullptr;
  d2in.mInputBuffers.mPtrGatedActAlpha = nullptr;
  d2in.mInputBuffers.mPtrGatedActBeta = nullptr;
  d2in.mInputBuffers.mPtrPerTokenSfA = nullptr;
  d2in.mInputBuffers.mPtrPerTokenSfB = nullptr;
  d2in.mInputBuffers.mPtrRouteMap = nullptr;
  d2in.mInputBuffers.mPtrTotalNumPaddedTokens = static_cast<int32_t const*>(dTotal2.p);
  d2in.mInputBuffers.mPtrNumNonExitingCtas = static_cast<int32_t const*>(dNonExit2.p);
  d2in.mInputBuffers.mPtrCtaIdxXyToBatchIdx = static_cast<int32_t const*>(dBatch2.p);
  d2in.mInputBuffers.mPtrCtaIdxXyToMnLimit = static_cast<int32_t const*>(dMnLimit2.p);
  d2in.mOutputBuffers.mPtrC = dC2.p;
  d2in.mOutputBuffers.mPtrSfC = nullptr;
  {
    std::vector<int32_t> const grid = bmm.getLaunchGrid(
        bmm.getOptionsFromConfigAndData(cfg2, d2in), o.maxCtas, smCount);
    btg::BatchedGemmInterface::ModuleCache cache;
    auto const err = bmm.run(cfg2, dWs2.p, d2in, nullptr, smCount, false, nullptr, cache);
    cudaError_t const ce = cudaDeviceSynchronize();
    std::printf("  P2M4_GEMM2 grid=(%d,%d) block=%u smem=%u err=%d sync=%s\n",
                grid.size() > 0 ? grid[0] : 0, grid.size() > 1 ? grid[1] : 0, cfg2.mNumThreadsPerCTA,
                cfg2.mSharedMemSize, err, cudaGetErrorName(ce));
    check(err == 0, "GEMM2 run returned 0", fmt("(%d)", err));
    check(ce == cudaSuccess, "GEMM2 stream synchronised cleanly", cudaGetErrorName(ce));
    if (err != 0 || ce != cudaSuccess) {
      cuDevicePrimaryCtxRelease(cd);
      return 1;
    }
  }
  res->c2.resize(static_cast<size_t>(o.bytesC2()), 0);
  cudaMemcpy(res->c2.data(), dC2.p, res->c2.size(), cudaMemcpyDeviceToHost);

  // ---------------- statistics ------------------------------------------
  int64_t const M2 = o.m2cols();
  for (int64_t r = 0; r < o.rowsBuf; ++r) {
    for (int64_t m = 0; m < M2; ++m) {
      uint8_t const c = res->c1[static_cast<size_t>(r * M2 + m)];
      ++res->c1Cells;
      if (c != 0) ++res->c1NonZero;
      res->c1Min = std::min<int>(res->c1Min, c);
      res->c1Max = std::max<int>(res->c1Max, c);
      // The identity probe: GEMM2's output at column j must be the dequantized
      // GEMM1 C at channel j % M2, in bf16 (exact: the single product is an
      // E4M3 grid value, which bf16 holds exactly).
      int64_t const blk = m / p2m3::kSfBlock;
      int64_t const off = p2m3::sf_offset(p2m3::SfLayout::R8c4, r, blk, o.rowsBuf, M2);
      int const kb = static_cast<int>(res->sfc1[static_cast<size_t>(off)]);
      double const scale = kb == 0 ? 0.0 : static_cast<double>(p2m3::e8m0_byte_to_scale(kb));
      float const want = static_cast<float>(static_cast<double>(p2m3::e4m3_to_f32_host(c)) * scale);
      for (int variant = 0; variant < 2; ++variant) {
        int64_t const src = variant == 0 ? m : (m ^ 1);
        if (o.plan.realRow[static_cast<size_t>(r)] && src < M2) {
          size_t const at = static_cast<size_t>(r * o.m2() + src);
          uint16_t const bits =
              static_cast<uint16_t>(res->c2[2 * at] | (static_cast<uint16_t>(res->c2[2 * at + 1]) << 8));
          float const got = p2m3::bf16_bits_to_f32(bits);
          if (variant == 0) {
            ++res->identityTotal;
            if (got == want) ++res->identityExact;
          } else if (got == want) {
            ++res->identitySwapExact;
          }
        }
      }
    }
  }
  for (int64_t r = 0; r < o.rowsBuf; ++r) {
    for (int64_t j = 0; j < o.m2(); ++j) {
      size_t const at = static_cast<size_t>(r * o.m2() + j);
      uint16_t const bits =
          static_cast<uint16_t>(res->c2[2 * at] | (static_cast<uint16_t>(res->c2[2 * at + 1]) << 8));
      float const v = p2m3::bf16_bits_to_f32(bits);
      ++res->c2Cells;
      if (v != 0.0f) ++res->c2NonZero;
    }
  }
  std::printf(
      "  P2M4_C1 codes=%lld nonzero=%lld min=%d max=%d sfc_bytes=%zu\n",
      static_cast<long long>(res->c1Cells), static_cast<long long>(res->c1NonZero), res->c1Min,
      res->c1Max, res->sfc1.size());
  std::printf("  P2M4_C2 cells=%lld nonzero=%lld\n", static_cast<long long>(res->c2Cells),
              static_cast<long long>(res->c2NonZero));
  std::printf("  P2M4_IDENTITY exact=%lld swap=%lld total=%lld (gemm2_out == dequant(gemm1_C))\n",
              static_cast<long long>(res->identityExact),
              static_cast<long long>(res->identitySwapExact),
              static_cast<long long>(res->identityTotal));
  check(res->identityExact == res->identityTotal,
        "the GEMM2 selection probe returns GEMM1's dequantized C bit-exactly",
        fmt("(%lld/%lld, adjacent-swap %lld)", static_cast<long long>(res->identityExact),
            static_cast<long long>(res->identityTotal),
            static_cast<long long>(res->identitySwapExact)));
  res->ran = true;
  cuDevicePrimaryCtxRelease(cd);
  return 0;
}

// ---- inputMode: load, golden, chain, container ---------------------------
int inputMode(LaunchOpts const& opt) {
  std::string const dir = opt.parityInputDir;
  if (dir.empty()) {
    std::printf("--parity-input needs <dir>\n");
    return 2;
  }
  Operands o;
  Kv manifest;
  if (loadOperands(dir, &o, &manifest) != 0) {
    std::printf("  [FAIL] parity input %s did not load\n", dir.c_str());
    return 1;
  }
  int const before = g_failures;

  Golden golden;
  if (!computeGolden(o, &golden)) {
    std::printf("  [FAIL] golden evaluation failed\n");
    return 1;
  }
  std::printf("  P2M4_GOLDEN rows=%lld models=%d cells_per_model=%zu\n",
              static_cast<long long>(golden.rows), kNumPairingModels,
              static_cast<size_t>(o.rowsBuf * o.m2cols()));

  ChainResult chain;
  if (!opt.parityCpuOnly) {
    if (chainLaunch(o, &chain) != 0) {
      std::printf("  [FAIL] the device chain did not complete\n");
      ++g_failures;
    }
  } else {
    std::printf("  P2M4_CPU_ONLY 1 (no device call; golden only)\n");
  }

  // Golden scores. With the kernel's C in hand we can report both normalizations:
  // own sfC (the model's full arithmetic + scale rule) and the kernel's sfC
  // (arithmetic only, the statistic the M3 round reported as 1850/8192).
  std::vector<int64_t> exact(static_cast<size_t>(kNumPairingModels), 0);
  std::vector<int64_t> within1(static_cast<size_t>(kNumPairingModels), 0);
  std::vector<int64_t> exactK(static_cast<size_t>(kNumPairingModels), 0);
  std::vector<int64_t> within1K(static_cast<size_t>(kNumPairingModels), 0);
  int64_t total = 0;
  int64_t sfTotal = 0;
  std::vector<int64_t> sfExact(static_cast<size_t>(kNumPairingModels), 0);
  std::vector<int64_t> sfWithin1(static_cast<size_t>(kNumPairingModels), 0);
  // The canonical four sampled rows, exactly the ones gemm1Golden uses, so the
  // numbers stay comparable with the 8192-code statistic of the M3 round.
  std::vector<int64_t> sampled;
  for (int64_t r = 0; r < o.paddedTokens && sampled.size() < 4;
       r += std::max<int64_t>(1, o.paddedTokens / 4)) {
    if (o.plan.realRow[static_cast<size_t>(r)]) sampled.push_back(r);
  }
  int64_t const M2 = o.m2cols();
  if (chain.ran) {
    for (int64_t r : sampled) {
      for (int64_t m = 0; m < M2; ++m) {
        int const got = static_cast<int>(chain.c1[static_cast<size_t>(r * M2 + m)]);
        ++total;
        for (int mi = 0; mi < kNumPairingModels; ++mi) {
          int const want = static_cast<int>(golden.codes[static_cast<size_t>(mi)][static_cast<size_t>(r * M2 + m)]);
          if (want == got) ++exact[static_cast<size_t>(mi)];
          if (std::abs(want - got) <= 1) ++within1[static_cast<size_t>(mi)];
        }
      }
      for (int64_t cb = 0; cb < M2 / p2m3::kSfBlock; ++cb) {
        int64_t const off = p2m3::sf_offset(p2m3::SfLayout::R8c4, r, cb, o.rowsBuf, M2);
        int const kb = static_cast<int>(chain.sfc1[static_cast<size_t>(off)]);
        double const scale = kb == 0 ? 0.0 : static_cast<double>(p2m3::e8m0_byte_to_scale(kb));
        ++sfTotal;
        for (int mi = 0; mi < kNumPairingModels; ++mi) {
          uint8_t const mine = golden.sfc[static_cast<size_t>(mi)][static_cast<size_t>(off)];
          if (mine == kb) ++sfExact[static_cast<size_t>(mi)];
          if (std::abs(static_cast<int>(mine) - kb) <= 1) ++sfWithin1[static_cast<size_t>(mi)];
        }
        if (scale > 0.0) {
          for (int i = 0; i < p2m3::kSfBlock; ++i) {
            int const got = static_cast<int>(chain.c1[static_cast<size_t>(r * M2 + cb * 32 + i)]);
            for (int mi = 0; mi < kNumPairingModels; ++mi) {
              int const want = static_cast<int>(p2m3::e4m3_from_f32(
                  golden.out[static_cast<size_t>(mi)][static_cast<size_t>(r * M2 + cb * 32 + i)] /
                  static_cast<float>(scale)));
              if (want == got) ++exactK[static_cast<size_t>(mi)];
              if (std::abs(want - got) <= 1) ++within1K[static_cast<size_t>(mi)];
            }
          }
        }
      }
    }
    for (int mi = 0; mi < kNumPairingModels; ++mi) {
      std::printf(
          "  P2M4_GOLDEN_SCORE model=%s cells=%lld own_sfc_exact=%lld within1=%lld "
          "kernel_sfc_exact=%lld within1=%lld sfbyte_exact=%lld within1=%lld/%lld\n",
          kPairingModels[mi].name, static_cast<long long>(total),
          static_cast<long long>(exact[static_cast<size_t>(mi)]),
          static_cast<long long>(within1[static_cast<size_t>(mi)]),
          static_cast<long long>(exactK[static_cast<size_t>(mi)]),
          static_cast<long long>(within1K[static_cast<size_t>(mi)]),
          static_cast<long long>(sfExact[static_cast<size_t>(mi)]),
          static_cast<long long>(sfWithin1[static_cast<size_t>(mi)]),
          static_cast<long long>(sfTotal));
    }
  }

  if (!opt.parityOutFile.empty()) {
    Container c;
    c.header.set("format", "p2m4-parity-run-1");
    c.header.set("tool", "p2-m2-trtllm-bmm-abi --parity-input");
    c.header.set("source_dir", dir);
    c.header.setInt("tokens", o.tokens);
    c.header.setInt("top_k", o.topK);
    c.header.setInt("experts", o.experts);
    c.header.setInt("tile_n", o.tileN);
    c.header.setInt("hidden", o.hidden);
    c.header.setInt("intermediate", o.inter);
    c.header.setInt("m1", o.m1());
    c.header.setInt("m2", o.m2());
    c.header.setInt("m2_cols", o.m2cols());
    c.header.setInt("rows_buf", o.rowsBuf);
    c.header.setInt("padded_tokens", o.paddedTokens);
    c.header.setInt("num_non_exiting_ctas", o.numNonExitingCtas);
    c.header.setInt("max_ctas", o.maxCtas);
    c.header.set("device_ran", chain.ran ? "1" : "0");
    if (chain.ran) {
      c.header.setInt("c1_nonzero", chain.c1NonZero);
      c.header.setInt("c1_cells", chain.c1Cells);
      c.header.setInt("c1_min", chain.c1Min);
      c.header.setInt("c1_max", chain.c1Max);
      c.header.setInt("identity_exact", chain.identityExact);
      c.header.setInt("identity_swap", chain.identitySwapExact);
      c.header.setInt("identity_total", chain.identityTotal);
      c.header.setInt("golden_vs_kernel_cells", total);
      for (int mi = 0; mi < kNumPairingModels; ++mi) {
        std::string const pre = std::string("golden_vs_kernel.") + kPairingModels[mi].name;
        c.header.setInt(pre + ".exact_own_sfc", exact[static_cast<size_t>(mi)]);
        c.header.setInt(pre + ".within1_own_sfc", within1[static_cast<size_t>(mi)]);
        c.header.setInt(pre + ".exact_kernel_sfc", exactK[static_cast<size_t>(mi)]);
        c.header.setInt(pre + ".within1_kernel_sfc", within1K[static_cast<size_t>(mi)]);
        c.header.setInt(pre + ".sfbyte_exact", sfExact[static_cast<size_t>(mi)]);
        c.header.setInt(pre + ".sfbyte_within1", sfWithin1[static_cast<size_t>(mi)]);
        c.header.setInt(pre + ".sfbyte_total", sfTotal);
      }
      c.add("c1_codes", "uint8", {o.rowsBuf, M2}, chain.c1.data(), chain.c1.size());
      c.add("c1_sfc", "uint8", {o.bytesSfC1()}, chain.sfc1.data(), chain.sfc1.size());
      c.add("c2_out", "bfloat16", {o.rowsBuf, o.m2()}, chain.c2.data(), chain.c2.size());
    }
    c.header.setInt("pairing_models", kNumPairingModels);
    for (int mi = 0; mi < kNumPairingModels; ++mi) {
      std::string const pre = std::string("golden.") + kPairingModels[mi].name;
      char const* name = kPairingModels[mi].name;
      c.add(std::string("golden_codes.") + name, "uint8", {o.rowsBuf, M2},
            golden.codes[static_cast<size_t>(mi)].data(),
            golden.codes[static_cast<size_t>(mi)].size());
      c.add(std::string("golden_sfc.") + name, "uint8", {o.bytesSfC1()},
            golden.sfc[static_cast<size_t>(mi)].data(), golden.sfc[static_cast<size_t>(mi)].size());
      int64_t g0 = 0, u0 = 0;
      pairingRows(mi, 0, M2, &g0, &u0);
      c.header.setInt(std::string("pairing.") + name + ".gate_row_0", g0);
      c.header.setInt(std::string("pairing.") + name + ".up_row_0", u0);
      (void)pre;
    }
    if (!c.write(opt.parityOutFile)) {
      std::printf("  [FAIL] could not write %s\n", opt.parityOutFile.c_str());
      ++g_failures;
    } else {
      std::printf("  P2M4_OUT file=%s buffers=%zu bytes_header=%zu failures=%d\n",
                  opt.parityOutFile.c_str(), c.buffers.size(), c.header.items.size(), g_failures);
    }
  } else if (!opt.parityCpuOnly) {
    std::printf("  note: no --parity-out file given; the run is not reproducible\n");
  }

  std::printf("--parity-input: %d failure(s)\n", g_failures - before);
  return (g_failures - before) == 0 ? 0 : 1;
}

}  // namespace parity
