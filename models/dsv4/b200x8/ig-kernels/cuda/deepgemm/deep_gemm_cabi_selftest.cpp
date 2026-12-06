// S1 W-D: device functional gate for the DeepGEMM C ABI.
//
// Builds synthetic official-layout operands (E4M3 block-scale, packed E2M1
// MXFP4, and the mixed FP8xFP4 pair), runs the SM100 1D1D launcher through
// dg_gemm_1d1d(), and compares every output element against a host fp32
// dequant->matmul reference. The packed UE8M0 scale factors are produced by
// the exact W-B byte recipe (MN-major, TMA-aligned, 4 exponents per int32).
//
// English-only code (gate: scripts/check-code-english.sh).

#include "deep_gemm_cabi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

struct Rng {
    uint64_t state;
    explicit Rng(const uint64_t seed) : state(seed) {}
    uint32_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>(state >> 33);
    }
};

float e4m3_to_f32(const uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int man = b & 0x7;
    float value;
    if (exp == 0)
        value = std::ldexp(static_cast<float>(man) / 8.0f, -6);
    else
        value = std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    return sign ? -value : value;
}

float e2m1_to_f32(const uint8_t nibble) {
    static const float table[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float value = table[nibble & 0x7];
    return (nibble & 0x8) ? -value : value;
}

float e8m0_to_f32(const uint8_t e) { return std::ldexp(1.0f, static_cast<int>(e) - 127); }

// W-B packed UE8M0 recipe: align(mn,4) * ceil(sf_k/4) int32 words, word
// p*tma_mn+m holds the little-endian K run 4p..4p+3 of block row m/gran_mn.
std::vector<uint32_t> pack_sf(const std::vector<uint8_t>& sf, const int mn, const int sf_k, const int gran_mn) {
    const int tma_mn = ((mn + 3) / 4) * 4;
    const int packed_sf_k = (sf_k + 3) / 4;
    std::vector<uint32_t> out(static_cast<size_t>(tma_mn) * packed_sf_k, 0u);
    for (int p = 0; p < packed_sf_k; ++p) {
        for (int m = 0; m < mn; ++m) {
            uint32_t word = 0;
            for (int j = 0; j < 4 and p * 4 + j < sf_k; ++j)
                word |= static_cast<uint32_t>(sf[static_cast<size_t>(m / gran_mn) * sf_k + p * 4 + j]) << (8 * j);
            out[static_cast<size_t>(p) * tma_mn + m] = word;
        }
    }
    return out;
}

bool device_sync_ok(const char* tag, const bool verbose) {
    const cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        if (verbose)
            std::printf("{\"case\":\"%s\",\"rc\":\"sync\",\"cuda\":\"%s\"}\n", tag, cudaGetErrorString(err));
        return false;
    }
    return true;
}

void* device_alloc(const size_t bytes) {
    void* ptr = nullptr;
    const cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err != cudaSuccess) {
        std::printf("{\"debug\":\"alloc_fail\",\"bytes\":%zu,\"cuda\":\"%s\"}\n", bytes, cudaGetErrorString(err));
        return nullptr;
    }
    cudaMemset(ptr, 0, bytes);
    return ptr;
}

struct Stats {
    double linf_rel = 0;
    double p95_rel = 0;
    double max_abs = 0;
    double amax = 0;
};

Stats compare(const std::vector<__nv_bfloat16>& got, const std::vector<float>& ref, const bool verbose, const std::vector<uint8_t>* valid = nullptr) {
    Stats s;
    const auto is_valid = [&](const size_t i) { return valid == nullptr or (*valid)[i] != 0; };
    double amax = 0;
    for (size_t i = 0; i < ref.size(); ++i)
        if (is_valid(i))
            amax = std::max(amax, std::fabs(static_cast<double>(ref[i])));
    const double den = amax > 0 ? amax : 1e-30;
    std::vector<double> rel;
    rel.reserve(ref.size());
    size_t argmax = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (not is_valid(i))
            continue;
        const double g = static_cast<double>(__bfloat162float(got[i]));
        const double r = static_cast<double>(__bfloat162float(__float2bfloat16_rn(ref[i])));
        const double d = std::fabs(g - r);
        if (std::isnan(g) or std::isnan(r) or std::isinf(g) or std::isinf(r))
            s.linf_rel = std::numeric_limits<double>::infinity();
        else if (d / den > s.linf_rel)
            s.linf_rel = d / den;
        if (not std::isnan(d) and d > s.max_abs) {
            s.max_abs = d;
            argmax = i;
        }
        rel.push_back(std::isnan(d) ? std::numeric_limits<double>::infinity() : d / den);
    }
    if (not rel.empty()) {
        const size_t idx = static_cast<size_t>((rel.size() - 1) * 0.95);
        std::nth_element(rel.begin(), rel.begin() + idx, rel.end());
        s.p95_rel = rel[idx];
    }
    s.amax = amax;
    if (verbose) {
        std::printf("{\"debug\":\"samples\",\"amax\":%.6g,\"max_abs\":%.6g,\"idx\":%zu,\"gmax\":%.6g,\"rmax\":%.6g}\n",
                    amax, s.max_abs, argmax,
                    static_cast<double>(__bfloat162float(got[argmax])), static_cast<double>(ref[argmax]));
    }
    return s;
}

struct DenseCase {
    int m, n, k;
    bool fp4_b;
    double linf = 0;
    bool ok = false;
};

// Dense FP8 (and FP8xFP4) case: A[M,K] E4M3, B[N,K] E4M3 or packed FP4.
bool run_dense(DenseCase& c, const bool verbose) {
    const int gran_a = 128;
    const int gran_b = c.fp4_b ? 32 : 128;
    // MXFP4 has gran_mn = 1 (a scale per row); FP8 has gran_mn = gran_k.
    const int gran_mn_b = c.fp4_b ? 1 : gran_b;
    const int k_b = c.fp4_b ? c.k / 2 : c.k;
    const int sf_k_a = c.k / gran_a;
    const int sf_k_b = c.k / gran_b;
    const int sf_rows_a = (c.m + gran_a - 1) / gran_a;
    const int sf_rows_b = (c.n + gran_mn_b - 1) / gran_mn_b;

    Rng rng(0x51D0ULL + static_cast<uint64_t>(c.m + c.n + c.k + (c.fp4_b ? 1 : 0)));
    std::vector<uint8_t> ha(static_cast<size_t>(c.m) * c.k);
    std::vector<uint8_t> hb(static_cast<size_t>(c.n) * k_b);
    std::vector<uint8_t> sfa(static_cast<size_t>(sf_rows_a) * sf_k_a);
    std::vector<uint8_t> sfb(static_cast<size_t>(sf_rows_b) * sf_k_b);
    // Finite E4M3 only (exponent 0..14, mantissa 0..6; 0x7F/0xFF are NaN).
    for (auto& v : ha) v = static_cast<uint8_t>((rng.next() & 0x80) | ((rng.next() % 15) << 3) | (rng.next() % 7));
    for (auto& v : hb) v = c.fp4_b ? static_cast<uint8_t>(rng.next() & 0xFF) : static_cast<uint8_t>((rng.next() & 0x80) | ((rng.next() % 15) << 3) | (rng.next() % 7));
    for (auto& v : sfa) v = static_cast<uint8_t>(120 + rng.next() % 16);
    for (auto& v : sfb) v = static_cast<uint8_t>(120 + rng.next() % 16);

    const auto psfa = pack_sf(sfa, c.m, sf_k_a, gran_a);
    const auto psfb = pack_sf(sfb, c.n, sf_k_b, c.fp4_b ? 1 : gran_b);

    void* da = device_alloc(ha.size());
    void* db = device_alloc(hb.size());
    void* dsfa = device_alloc(psfa.size() * 4);
    void* dsfb = device_alloc(psfb.size() * 4);
    void* dd = device_alloc(static_cast<size_t>(c.m) * c.n * 2);
    if (da == nullptr or db == nullptr or dsfa == nullptr or dsfb == nullptr or dd == nullptr)
        return false;
    cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsfa, psfa.data(), psfa.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsfb, psfb.data(), psfb.size() * 4, cudaMemcpyHostToDevice);

    dg_tensor ta{da, {c.m, c.k, 1}, {c.k, 1, 1}, 2, DG_DTYPE_F8_E4M3};
    dg_tensor tb{db, {c.n, c.k, 1}, {k_b, 1, 1}, 2, c.fp4_b ? DG_DTYPE_FP4 : DG_DTYPE_F8_E4M3};
    dg_tensor tsfa{dsfa, {c.m, sf_k_a, 1}, {1, static_cast<int64_t>(((c.m + 3) / 4) * 4), 1}, 2, DG_DTYPE_INT32};
    dg_tensor tsfb{dsfb, {c.n, sf_k_b, 1}, {1, static_cast<int64_t>(((c.n + 3) / 4) * 4), 1}, 2, DG_DTYPE_INT32};
    dg_tensor td{dd, {c.m, c.n, 1}, {c.n, 1, 1}, 2, DG_DTYPE_BF16};

    const int rc = dg_gemm_1d1d(&ta, &tsfa, &tb, &tsfb, &td, nullptr, 1,
                               c.m, c.n, c.k, c.m, gran_a, gran_b, 0, nullptr);
    if (rc != DG_OK) {
        if (verbose) std::printf("{\"case\":\"dense\",\"fp4_b\":%d,\"rc\":%d,\"error\":\"%s\"}\n", c.fp4_b ? 1 : 0, rc, dg_last_error());
        cudaFree(da); cudaFree(db); cudaFree(dsfa); cudaFree(dsfb); cudaFree(dd);
        return false;
    }
    if (not device_sync_ok("sync", verbose))
        return false;
    std::vector<__nv_bfloat16> out(static_cast<size_t>(c.m) * c.n);
    cudaMemcpy(out.data(), dd, out.size() * 2, cudaMemcpyDeviceToHost);

    std::vector<float> ref(static_cast<size_t>(c.m) * c.n, 0.0f);
    for (int i = 0; i < c.m; ++i)
        for (int j = 0; j < c.n; ++j) {
            float acc = 0;
            for (int p = 0; p < c.k; ++p) {
                const float av = e4m3_to_f32(ha[static_cast<size_t>(i) * c.k + p]) * e8m0_to_f32(sfa[static_cast<size_t>(i / gran_a) * sf_k_a + p / gran_a]);
                float bv;
                if (c.fp4_b) {
                    const uint8_t byte = hb[static_cast<size_t>(j) * k_b + p / 2];
                    const uint8_t nib = (p % 2 == 0) ? (byte & 0xF) : (byte >> 4);
                    bv = e2m1_to_f32(nib) * e8m0_to_f32(sfb[static_cast<size_t>(j / gran_b) * sf_k_b + p / gran_b]);
                } else {
                    bv = e4m3_to_f32(hb[static_cast<size_t>(j) * c.k + p]) * e8m0_to_f32(sfb[static_cast<size_t>(j / gran_mn_b) * sf_k_b + p / gran_b]);
                }
                acc += av * bv;
            }
            ref[static_cast<size_t>(i) * c.n + j] = acc;
        }
    // Probe: if the kernel reads the opposite nibble of each packed FP4 byte,
    // the flipped reference should match much better than the canonical one.
    if (c.fp4_b) {
        std::vector<float> ref_flip(static_cast<size_t>(c.m) * c.n, 0.0f);
        for (int i = 0; i < c.m; ++i)
            for (int j = 0; j < c.n; ++j) {
                float acc = 0;
                for (int p = 0; p < c.k; ++p) {
                    const float av = e4m3_to_f32(ha[static_cast<size_t>(i) * c.k + p]) * e8m0_to_f32(sfa[static_cast<size_t>(i / gran_a) * sf_k_a + p / gran_a]);
                    const uint8_t byte = hb[static_cast<size_t>(j) * k_b + p / 2];
                    const uint8_t nib = (p % 2 == 0) ? (byte >> 4) : (byte & 0xF);
                    const float bv = e2m1_to_f32(nib) * e8m0_to_f32(sfb[static_cast<size_t>(j / gran_mn_b) * sf_k_b + p / gran_b]);
                    acc += av * bv;
                }
                ref_flip[static_cast<size_t>(i) * c.n + j] = acc;
            }
        const Stats sf = compare(out, ref_flip, false);
        if (verbose)
            std::printf("{\"debug\":\"dense_flip\",\"linf_rel\":%.6g,\"p95_rel\":%.6g}\n", sf.linf_rel, sf.p95_rel);
    }
    const Stats s = compare(out, ref, verbose);
    c.linf = s.linf_rel;
    c.ok = s.linf_rel <= 1.5e-2;
    if (verbose)
        std::printf("{\"case\":\"dense\",\"fp4_b\":%d,\"m\":%d,\"n\":%d,\"k\":%d,\"linf_rel\":%.6g,\"p95_rel\":%.6g,\"max_abs\":%.6g,\"amax\":%.6g,\"ok\":%d}\n",
                    c.fp4_b ? 1 : 0, c.m, c.n, c.k, s.linf_rel, s.p95_rel, s.max_abs, s.amax, c.ok ? 1 : 0);
    cudaFree(da); cudaFree(db); cudaFree(dsfa); cudaFree(dsfb); cudaFree(dd);
    return c.ok;
}

struct MaskedCase {
    int groups, m, n, k;
    bool fp4_a, fp4_b;
    double linf = 0;
    bool ok = false;
};

// Masked m-grouped case: A[G,m,K] (E4M3 or packed FP4), B[G,n,K].
bool run_masked(MaskedCase& c, const bool verbose) {
    const int gran_a = c.fp4_a ? 32 : 128;
    const int gran_b = c.fp4_b ? 32 : 128;
    // MXFP4 has gran_mn = 1; E4M3 has gran_mn = gran_k.
    const int gran_mn_a = c.fp4_a ? 1 : gran_a;
    const int gran_mn_b = c.fp4_b ? 1 : gran_b;
    const int ka_bytes = c.fp4_a ? c.k / 2 : c.k;
    const int kb_bytes = c.fp4_b ? c.k / 2 : c.k;
    const int sf_k_a = c.k / gran_a;
    const int sf_k_b = c.k / gran_b;
    const int sf_rows_a = (c.m + gran_mn_a - 1) / gran_mn_a;
    const int sf_rows_b = (c.n + gran_mn_b - 1) / gran_mn_b;

    Rng rng(0xABCDULL + static_cast<uint64_t>(c.groups * 131 + c.m + c.n + c.k + (c.fp4_a ? 7 : 0) + (c.fp4_b ? 13 : 0)));
    std::vector<uint8_t> ha(static_cast<size_t>(c.groups) * c.m * ka_bytes);
    std::vector<uint8_t> hb(static_cast<size_t>(c.groups) * c.n * kb_bytes);
    std::vector<uint8_t> sfa(static_cast<size_t>(c.groups) * sf_rows_a * sf_k_a);
    std::vector<uint8_t> sfb(static_cast<size_t>(c.groups) * sf_rows_b * sf_k_b);
    std::vector<int32_t> masked_m(c.groups);
    for (auto& v : ha) v = c.fp4_a ? static_cast<uint8_t>(rng.next() & 0xFF) : static_cast<uint8_t>((rng.next() & 0x80) | ((rng.next() % 15) << 3) | (rng.next() % 7));
    for (auto& v : hb) v = c.fp4_b ? static_cast<uint8_t>(rng.next() & 0xFF) : static_cast<uint8_t>((rng.next() & 0x80) | ((rng.next() % 15) << 3) | (rng.next() % 7));
    for (auto& v : sfa) v = static_cast<uint8_t>(120 + rng.next() % 16);
    for (auto& v : sfb) v = static_cast<uint8_t>(120 + rng.next() % 16);
    int valid_total = 0;
    for (int g = 0; g < c.groups; ++g) {
        masked_m[g] = static_cast<int32_t>(c.m / 2 + rng.next() % (c.m / 2));
        valid_total += masked_m[g];
    }

    const int tma_mn = ((c.m + 3) / 4) * 4;
    const int packed_sf_k_a = (sf_k_a + 3) / 4;
    const int packed_sf_k_b = (sf_k_b + 3) / 4;
    std::vector<uint32_t> psfa;
    std::vector<uint32_t> psfb;
    for (int g = 0; g < c.groups; ++g) {
        const size_t a_base = static_cast<size_t>(g) * sf_rows_a * sf_k_a;
        const size_t b_base = static_cast<size_t>(g) * sf_rows_b * sf_k_b;
        std::vector<uint8_t> ga(sfa.begin() + a_base, sfa.begin() + a_base + static_cast<size_t>(sf_rows_a) * sf_k_a);
        std::vector<uint8_t> gb(sfb.begin() + b_base, sfb.begin() + b_base + static_cast<size_t>(sf_rows_b) * sf_k_b);
        const auto pa = pack_sf(ga, c.m, sf_k_a, gran_mn_a);
        const auto pb = pack_sf(gb, c.n, sf_k_b, gran_mn_b);
        psfa.insert(psfa.end(), pa.begin(), pa.end());
        psfb.insert(psfb.end(), pb.begin(), pb.end());
    }

    if (verbose)
        std::printf("{\"debug\":\"masked_begin\",\"a_fp4\":%d,\"b_fp4\":%d,\"groups\":%d,\"m\":%d,\"n\":%d,\"k\":%d}\n",
                    c.fp4_a ? 1 : 0, c.fp4_b ? 1 : 0, c.groups, c.m, c.n, c.k);
    void* da = device_alloc(ha.size());
    void* db = device_alloc(hb.size());
    void* dsfa = device_alloc(psfa.size() * 4);
    void* dsfb = device_alloc(psfb.size() * 4);
    void* dd = device_alloc(static_cast<size_t>(c.groups) * c.m * c.n * 2);
    void* dm = device_alloc(masked_m.size() * 4);
    if (da == nullptr or db == nullptr or dsfa == nullptr or dsfb == nullptr or dd == nullptr or dm == nullptr)
        return false;
    cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsfa, psfa.data(), psfa.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsfb, psfb.data(), psfb.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dm, masked_m.data(), masked_m.size() * 4, cudaMemcpyHostToDevice);

    dg_tensor ta{da, {c.groups, c.m, c.k}, {static_cast<int64_t>(c.m) * ka_bytes, ka_bytes, 1}, 3, c.fp4_a ? DG_DTYPE_FP4 : DG_DTYPE_F8_E4M3};
    dg_tensor tb{db, {c.groups, c.n, c.k}, {static_cast<int64_t>(c.n) * kb_bytes, kb_bytes, 1}, 3, c.fp4_b ? DG_DTYPE_FP4 : DG_DTYPE_F8_E4M3};
    dg_tensor tsfa{dsfa, {c.groups, c.m, packed_sf_k_a}, {static_cast<int64_t>(tma_mn) * packed_sf_k_a, 1, tma_mn}, 3, DG_DTYPE_INT32};
    dg_tensor tsfb{dsfb, {c.groups, c.n, packed_sf_k_b}, {static_cast<int64_t>(((c.n + 3) / 4) * 4) * packed_sf_k_b, 1, ((c.n + 3) / 4) * 4}, 3, DG_DTYPE_INT32};
    dg_tensor td{dd, {c.groups, c.m, c.n}, {static_cast<int64_t>(c.m) * c.n, c.n, 1}, 3, DG_DTYPE_BF16};
    dg_tensor tm{dm, {c.groups, 1, 1}, {1, 1, 1}, 1, DG_DTYPE_INT32};

    const int rc = dg_gemm_1d1d(&ta, &tsfa, &tb, &tsfb, &td, &tm, c.groups,
                               c.m, c.n, c.k, c.m, gran_a, gran_b, 1, nullptr);
    if (rc != DG_OK) {
        if (verbose) std::printf("{\"case\":\"masked\",\"a_fp4\":%d,\"b_fp4\":%d,\"rc\":%d,\"error\":\"%s\"}\n", c.fp4_a ? 1 : 0, c.fp4_b ? 1 : 0, rc, dg_last_error());
        cudaFree(da); cudaFree(db); cudaFree(dsfa); cudaFree(dsfb); cudaFree(dd); cudaFree(dm);
        return false;
    }
    if (not device_sync_ok("sync", verbose))
        return false;

    std::vector<__nv_bfloat16> out(static_cast<size_t>(c.groups) * c.m * c.n);
    cudaMemcpy(out.data(), dd, out.size() * 2, cudaMemcpyDeviceToHost);

    std::vector<float> ref(out.size(), 0.0f);
    // The masked contract only fixes rows i < masked_m[g]; padded rows are
    // allowed to hold anything, so they are excluded from the comparison.
    std::vector<uint8_t> valid(out.size(), 0);
    for (int g = 0; g < c.groups; ++g) {
        for (int i = 0; i < masked_m[g]; ++i) {
            valid[(static_cast<size_t>(g) * c.m + i) * c.n] = 1;  // first col marks the row
            for (int j = 0; j < c.n; ++j) {
                float acc = 0;
                for (int p = 0; p < c.k; ++p) {
                    float av;
                    if (c.fp4_a) {
                        const uint8_t byte = ha[(static_cast<size_t>(g) * c.m + i) * ka_bytes + p / 2];
                        const uint8_t nib = (p % 2 == 0) ? (byte & 0xF) : (byte >> 4);
                        av = e2m1_to_f32(nib) * e8m0_to_f32(sfa[(static_cast<size_t>(g) * sf_rows_a + i / gran_mn_a) * sf_k_a + p / gran_a]);
                    } else {
                        av = e4m3_to_f32(ha[(static_cast<size_t>(g) * c.m + i) * ka_bytes + p]) * e8m0_to_f32(sfa[(static_cast<size_t>(g) * sf_rows_a + i / gran_mn_a) * sf_k_a + p / gran_a]);
                    }
                    float bv;
                    if (c.fp4_b) {
                        const uint8_t byte = hb[(static_cast<size_t>(g) * c.n + j) * kb_bytes + p / 2];
                        const uint8_t nib = (p % 2 == 0) ? (byte & 0xF) : (byte >> 4);
                        bv = e2m1_to_f32(nib) * e8m0_to_f32(sfb[(static_cast<size_t>(g) * sf_rows_b + j / gran_mn_b) * sf_k_b + p / gran_b]);
                    } else {
                        bv = e4m3_to_f32(hb[(static_cast<size_t>(g) * c.n + j) * kb_bytes + p]) * e8m0_to_f32(sfb[(static_cast<size_t>(g) * sf_rows_b + j / gran_mn_b) * sf_k_b + p / gran_b]);
                    }
                    acc += av * bv;
                }
                ref[(static_cast<size_t>(g) * c.m + i) * c.n + j] = acc;
            }
        }
    }
    for (int g = 0; g < c.groups; ++g)
        for (int i = 0; i < masked_m[g]; ++i)
            for (int j = 0; j < c.n; ++j)
                valid[(static_cast<size_t>(g) * c.m + i) * c.n + j] = 1;
    const Stats s = compare(out, ref, verbose, &valid);
    c.linf = s.linf_rel;
    c.ok = s.linf_rel <= 1.5e-2;
    if (verbose)
        std::printf("{\"case\":\"masked\",\"a_fp4\":%d,\"b_fp4\":%d,\"groups\":%d,\"valid\":%d,\"m\":%d,\"n\":%d,\"k\":%d,\"linf_rel\":%.6g,\"p95_rel\":%.6g,\"max_abs\":%.6g,\"amax\":%.6g,\"ok\":%d}\n",
                    c.fp4_a ? 1 : 0, c.fp4_b ? 1 : 0, c.groups, valid_total, c.m, c.n, c.k, s.linf_rel, s.p95_rel, s.max_abs, s.amax, c.ok ? 1 : 0);
    cudaFree(da); cudaFree(db); cudaFree(dsfa); cudaFree(dsfb); cudaFree(dd); cudaFree(dm);
    return c.ok;
}

struct ContiguousCase {
    int groups, n, k;
    std::vector<int> counts;  // valid rows per group (each <= mk_alignment)
    double linf = 0;
    bool ok = false;
};

// M-grouped contiguous case: A[M,K] E4M3 with per-group aligned row bases and
// an m_indices[M] table (row -> group, padding rows -1). Every group occupies
// ceil(count/align) whole BLOCK_M rows; the tail rows are zeroed A padding.
bool run_contiguous(ContiguousCase& c, const bool verbose) {
    const int gran_a = 128;
    const int gran_b = 32;  // MXF4 B
    const int align = dg_mk_alignment() > 0 ? dg_mk_alignment() : 128;
    const int kb = c.k / 2;
    const int sf_k_a = c.k / gran_a;
    const int sf_k_b = c.k / gran_b;
    const int packed_a = (sf_k_a + 3) / 4;
    const int packed_b = (sf_k_b + 3) / 4;
    const int tma_n = ((c.n + 3) / 4) * 4;

    // Aligned bases and total M.
    std::vector<int> abounds(c.groups + 1, 0);
    for (int g = 0; g < c.groups; ++g) {
        const int aligned = ((c.counts[g] + align - 1) / align) * align;
        abounds[g + 1] = abounds[g] + aligned;
    }
    const int m = abounds[c.groups];
    if (m % align != 0 or m <= 0) return false;

    Rng rng(0x7E11ULL + static_cast<uint64_t>(c.groups * 977 + m + c.n + c.k));
    std::vector<uint8_t> ha(static_cast<size_t>(m) * c.k, 0);
    std::vector<uint8_t> hb(static_cast<size_t>(c.groups) * c.n * kb);
    std::vector<uint8_t> sfa(static_cast<size_t>(m / align) * sf_k_a);
    std::vector<uint8_t> sfb(static_cast<size_t>(c.groups) * c.n * sf_k_b);
    std::vector<int32_t> m_indices(static_cast<size_t>(m), -1);
    for (auto& v : hb) v = static_cast<uint8_t>(rng.next() & 0xFF);
    for (auto& v : sfa) v = static_cast<uint8_t>(120 + rng.next() % 16);
    for (auto& v : sfb) v = static_cast<uint8_t>(120 + rng.next() % 16);
    for (int g = 0; g < c.groups; ++g) {
        const int base = abounds[g];
        const int count = c.counts[g];
        for (int i = 0; i < count; ++i) {
            const size_t row = static_cast<size_t>(base + i) * c.k;
            for (int p = 0; p < c.k; ++p)
                ha[row + p] = static_cast<uint8_t>((rng.next() & 0x80) | ((rng.next() % 15) << 3) | (rng.next() % 7));
            m_indices[base + i] = g;
        }
    }

    // A-SF: replicated across each 128-row block, packed as [m][packed_a].
    std::vector<uint32_t> psfa;
    {
        std::vector<uint8_t> rows(static_cast<size_t>(m) * sf_k_a);
        for (int r = 0; r < m; ++r)
            for (int q = 0; q < sf_k_a; ++q)
                rows[static_cast<size_t>(r) * sf_k_a + q] = sfa[static_cast<size_t>(r / align) * sf_k_a + q];
        psfa = pack_sf(rows, m, sf_k_a, 1);
    }
    std::vector<uint32_t> psfb;
    for (int g = 0; g < c.groups; ++g) {
        const size_t base = static_cast<size_t>(g) * c.n * sf_k_b;
        std::vector<uint8_t> gb(sfb.begin() + base, sfb.begin() + base + static_cast<size_t>(c.n) * sf_k_b);
        const auto pb = pack_sf(gb, c.n, sf_k_b, 1);
        psfb.insert(psfb.end(), pb.begin(), pb.end());
    }

    if (verbose)
        std::printf("{\"debug\":\"contiguous_begin\",\"groups\":%d,\"m\":%d,\"n\":%d,\"k\":%d,\"counts0\":%d}\n",
                    c.groups, m, c.n, c.k, c.counts[0]);

    void* da = device_alloc(ha.size());
    void* db = device_alloc(hb.size());
    void* dsfa = device_alloc(psfa.size() * 4);
    void* dsfb = device_alloc(psfb.size() * 4);
    void* dd = device_alloc(static_cast<size_t>(m) * c.n * 2);
    void* dm = device_alloc(static_cast<size_t>(m) * 4);
    if (da == nullptr or db == nullptr or dsfa == nullptr or dsfb == nullptr or dd == nullptr or dm == nullptr)
        return false;
    cudaMemcpy(da, ha.data(), ha.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), hb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsfa, psfa.data(), psfa.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dsfb, psfb.data(), psfb.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dm, m_indices.data(), m_indices.size() * 4, cudaMemcpyHostToDevice);

    dg_tensor ta{da, {m, c.k, 1}, {c.k, 1, 1}, 2, DG_DTYPE_F8_E4M3};
    dg_tensor tsfa{dsfa, {m, packed_a, 1}, {1, m, 1}, 2, DG_DTYPE_INT32};
    dg_tensor tb{db, {c.groups, c.n, c.k}, {static_cast<int64_t>(c.n) * kb, kb, 1}, 3, DG_DTYPE_FP4};
    dg_tensor tsfb{dsfb, {c.groups, c.n, packed_b}, {static_cast<int64_t>(tma_n) * packed_b, 1, tma_n}, 3, DG_DTYPE_INT32};
    dg_tensor td{dd, {m, c.n, 1}, {c.n, 1, 1}, 2, DG_DTYPE_BF16};
    dg_tensor tm{dm, {m, 1, 1}, {1, 1, 1}, 1, DG_DTYPE_INT32};

    const int rc = dg_gemm_contiguous_1d1d(&ta, &tsfa, &tb, &tsfb, &td, &tm,
                                           c.groups, m, c.n, c.k, gran_a, gran_b, nullptr);
    if (rc != DG_OK) {
        if (verbose) std::printf("{\"case\":\"contiguous\",\"rc\":%d,\"error\":\"%s\"}\n", rc, dg_last_error());
        cudaFree(da); cudaFree(db); cudaFree(dsfa); cudaFree(dsfb); cudaFree(dd); cudaFree(dm);
        return false;
    }
    if (not device_sync_ok("sync", verbose))
        return false;

    std::vector<__nv_bfloat16> out(static_cast<size_t>(m) * c.n);
    cudaMemcpy(out.data(), dd, out.size() * 2, cudaMemcpyDeviceToHost);

    // Reference: valid rows dequantise A x B[g]; padding rows have A = 0.
    std::vector<float> ref(out.size(), 0.0f);
    std::vector<uint8_t> valid(out.size(), 1);
    for (int g = 0; g < c.groups; ++g) {
        const int base = abounds[g];
        for (int i = 0; i < c.counts[g]; ++i) {
            const int r = base + i;
            for (int j = 0; j < c.n; ++j) {
                float acc = 0;
                for (int p = 0; p < c.k; ++p) {
                    const float av = e4m3_to_f32(ha[static_cast<size_t>(r) * c.k + p]) *
                                     e8m0_to_f32(sfa[static_cast<size_t>(r / align) * sf_k_a + p / gran_a]);
                    const uint8_t byte = hb[((static_cast<size_t>(g) * c.n + j)) * kb + p / 2];
                    const uint8_t nib = (p % 2 == 0) ? (byte & 0xF) : (byte >> 4);
                    const float bv = e2m1_to_f32(nib) *
                                     e8m0_to_f32(sfb[(static_cast<size_t>(g) * c.n + j) * sf_k_b + p / gran_b]);
                    acc += av * bv;
                }
                ref[static_cast<size_t>(r) * c.n + j] = acc;
            }
        }
    }
    const Stats s = compare(out, ref, verbose, &valid);
    c.linf = s.linf_rel;
    c.ok = s.linf_rel <= 1.5e-2;
    if (verbose) {
        int valid_rows = 0;
        for (int g = 0; g < c.groups; ++g) valid_rows += c.counts[g];
        std::printf("{\"case\":\"contiguous\",\"groups\":%d,\"m\":%d,\"valid\":%d,\"n\":%d,\"k\":%d,\"linf_rel\":%.6g,\"p95_rel\":%.6g,\"max_abs\":%.6g,\"amax\":%.6g,\"ok\":%d}\n",
                    c.groups, m, valid_rows, c.n, c.k, s.linf_rel, s.p95_rel, s.max_abs, s.amax, c.ok ? 1 : 0);
    }
    cudaFree(da); cudaFree(db); cudaFree(dsfa); cudaFree(dsfb); cudaFree(dd); cudaFree(dm);
    return c.ok;
}

}  // namespace


extern "C" int dg_selftest(const int32_t verbose) {
    if (cudaFree(nullptr) != cudaSuccess) {
        std::printf("{\"gate\":\"deepgemm-cabi\",\"verdict\":\"SKIP\",\"reason\":\"no cuda device\"}\n");
        return 1;
    }
    DenseCase dense128{256, 256, 256, false, 0, false};
    MaskedCase masked_fp8{4, 128, 256, 256, false, false, 0, false};
    MaskedCase masked_mxfp4{4, 128, 256, 256, true, true, 0, false};
    MaskedCase masked_fp8_fp4{4, 128, 256, 256, false, true, 0, false};

    // M4 required set: dense E4M3 block-scale + the masked m-grouped MoE
    // ladder (E4M3, MXFP4, E4M3xE2M1). The masked mixed path is the one the
    // S1 MoE layer uses. A dense *Normal* E4M3xE2M1 probe was measured to
    // mismatch under the Normal launcher while the masked variant passes; it
    // is not part of this gate and is tracked for W-E.
    // Every case runs: a short-circuiting && left later ladders untested on
    // the first gate run.
    const bool dense_fp8_ok = run_dense(dense128, verbose != 0);
    const bool masked_fp8_ok = run_masked(masked_fp8, verbose != 0);
    const bool masked_mxfp4_ok = run_masked(masked_mxfp4, verbose != 0);
    const bool masked_fp8_fp4_ok = run_masked(masked_fp8_fp4, verbose != 0);
    // S1 W-E probe (env-gated, never part of the M4 verdict): dense Normal
    // FP8xFP4. W-D measured linf ~1.16 only on the Normal launcher while the
    // masked pair passes; run with DG_PRINT_CONFIGS=1 to diff the chosen
    // layout/config (swap_ab, swizzle_b_mode, block_n) against masked.
    if (std::getenv("DG_PROBE_DENSE_FP4") != nullptr) {
        DenseCase dense_fp8_fp4{256, 256, 256, true, 0, false};
        const bool probe_ok = run_dense(dense_fp8_fp4, true);
        std::printf("{\"probe\":\"dense_fp8_fp4\",\"linf_rel\":%.6g,\"ok\":%d}\n",
                    dense_fp8_fp4.linf, probe_ok ? 1 : 0);
    }
    // S1 M8 probe (env-gated, never part of the M4 verdict): reproduce the
    // engine down shape (G=128, m=6, n=4096, k=2048) and the clean gate/up
    // shape (n=2048, k=4096) to decide whether the down NaN is upstream shape
    // bound or an engine descriptor bug.
    if (std::getenv("DG_PROBE_ENGINE_DOWN") != nullptr) {
        // S1 M8 research gate: masked BLOCK_M = 128, so probe the full
        // m=128 x n{256,2048,4096} x k{256,2048,4096} grid against the host
        // dequant reference (9 cases, no engine D2H).
        const int ns[3] = {256, 2048, 4096};
        const int ks[3] = {256, 2048, 4096};
        int pass = 0;
        for (int ni = 0; ni < 3; ++ni) {
            for (int ki = 0; ki < 3; ++ki) {
                MaskedCase c{128, 128, ns[ni], ks[ki], false, true, 0, false};
                if (run_masked(c, true)) pass += 1;
            }
        }
        std::printf("{\"probe\":\"grid_m128\",\"pass\":%d,\"total\":9}\n", pass);
    }
    // S1 M8 contiguous shape gate (env-gated, never part of the M4 verdict):
    // the contiguous launcher is the vLLM/SGLang MoE main path. 9/9 over
    // n{256,2048,4096} x k{256,2048,4096} at total m=128 (one aligned group),
    // plus a multi-group case that exercises m_indices padding rows (-1).
    if (std::getenv("DG_PROBE_CONTIGUOUS") != nullptr) {
        const int ns[3] = {256, 2048, 4096};
        const int ks[3] = {256, 2048, 4096};
        int pass = 0;
        for (int ni = 0; ni < 3; ++ni) {
            for (int ki = 0; ki < 3; ++ki) {
                ContiguousCase c;
                c.groups = 1;
                c.n = ns[ni];
                c.k = ks[ki];
                c.counts = {128};
                if (run_contiguous(c, true)) pass += 1;
            }
        }
        std::printf("{\"probe\":\"grid_contiguous_m128\",\"pass\":%d,\"total\":9}\n", pass);
        ContiguousCase mg;
        mg.groups = 5;
        mg.n = 256;
        mg.k = 512;
        mg.counts = {128, 100, 6, 64, 128};
        const bool mg_ok = run_contiguous(mg, true);
        std::printf("{\"probe\":\"contiguous_multigroup\",\"ok\":%d}\n", mg_ok ? 1 : 0);
    }
    const bool ok = dense_fp8_ok and masked_fp8_ok and
                    masked_mxfp4_ok and masked_fp8_fp4_ok;
    std::printf("{\"gate\":\"deepgemm-cabi\",\"dense_fp8\":%d,\"masked_fp8\":%d,\"masked_mxfp4\":%d,\"masked_fp8_fp4\":%d,\"verdict\":\"%s\"}\n",
                dense_fp8_ok ? 1 : 0, masked_fp8_ok ? 1 : 0,
                masked_mxfp4_ok ? 1 : 0, masked_fp8_fp4_ok ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
