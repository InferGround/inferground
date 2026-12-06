/* ROUTE-E0: slab fingerprints for the paired device A/B (parent item vi).
 *
 * Both arms must be tied to the input they actually consumed, so each prints the
 * md5 of its own weight slab. The two slabs are DIFFERENT formats on purpose --
 * the DeepGEMM arm consumes the MXFP4 17 B/32 container from
 * dg_expert_container.h and the mmq arm consumes the ggml MXFP4 slab from the
 * same header -- so the two digests are identity labels, not a comparison. What
 * they prove is that a run can be tied to one specific pair of inputs, and that
 * both were derived from the same fp32 source (value_at seed 0xB0).
 *
 * This translation unit is host-only: no CUDA include, no device call. It is
 * linked into the DeepGEMM route library and into the CPU-only self-check so the
 * digests can be produced on the build machine as well.
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "dg_expert_container.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

/* RFC 1321, mirrored from the repository implementation at
 * ig-engine/src/bin/ig-ep-cli.rs:4434 so producer and verifier cannot drift. */
const uint32_t kS[64] = {
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9,  14, 20, 5, 9,  14, 20,
    5, 9,  14, 20, 5, 9,  14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
};
const uint32_t kK[64] = {
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
    0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
    0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
    0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
    0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
    0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
    0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
    0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
    0xeb86d391,
};

std::string md5_hex(const std::vector<uint8_t>& data) {
    std::vector<uint8_t> msg = data;
    const uint64_t bit_len = static_cast<uint64_t>(data.size()) * 8u;
    msg.push_back(0x80);
    while (msg.size() % 64 != 56)
        msg.push_back(0);
    for (int i = 0; i < 8; ++i)
        msg.push_back(static_cast<uint8_t>((bit_len >> (8 * i)) & 0xFFu));
    uint32_t a0 = 0x67452301u, b0 = 0xefcdab89u, c0 = 0x98badcfeu, d0 = 0x10325476u;
    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t m[16];
        for (int i = 0; i < 16; ++i)
            m[i] = static_cast<uint32_t>(msg[off + 4 * i]) |
                   (static_cast<uint32_t>(msg[off + 4 * i + 1]) << 8) |
                   (static_cast<uint32_t>(msg[off + 4 * i + 2]) << 16) |
                   (static_cast<uint32_t>(msg[off + 4 * i + 3]) << 24);
        uint32_t a = a0, b = b0, c = c0, d = d0;
        for (int i = 0; i < 64; ++i) {
            uint32_t f = 0, g = 0;
            if (i < 16) {
                f = (b & c) | (~b & d);
                g = static_cast<uint32_t>(i);
            } else if (i < 32) {
                f = (d & b) | (~d & c);
                g = static_cast<uint32_t>(5 * i + 1) % 16u;
            } else if (i < 48) {
                f = b ^ c ^ d;
                g = static_cast<uint32_t>(3 * i + 5) % 16u;
            } else {
                f = c ^ (b | ~d);
                g = static_cast<uint32_t>(7 * i) % 16u;
            }
            const uint32_t tmp = d;
            d = c;
            c = b;
            const uint32_t x = a + f + kK[i] + m[g];
            b = b + ((x << kS[i]) | (x >> (32 - kS[i])));
            a = tmp;
        }
        a0 += a;
        b0 += b;
        c0 += c;
        d0 += d;
    }
    /* RFC 1321 serialises the state words little-endian, so print each word
     * lowest byte first. The first implementation printed the words numerically
     * and the known-answer test caught it: md5(abc) came out
     * 98500190b04fd23c7d3f96d6727fe128, every word byte-reversed, instead of
     * 900150983cd24fb0d6963f7d28e17f72. */
    char buf[40];
    char* cur = buf;
    const uint32_t words[4] = {a0, b0, c0, d0};
    for (int w = 0; w < 4; ++w)
        for (int i = 0; i < 4; ++i)
            cur += std::snprintf(cur, 3, "%02x", (words[w] >> (8 * i)) & 0xFFu);
    return std::string(buf);
}

}  // namespace

/* Fill a host buffer with one arm weight slab, built from the shared fp32
 * source. This is what the paired device arm uploads, so the bytes it measures
 * are exactly the bytes the digest function above fingerprints -- one code path,
 * not two. Returns the number of bytes written, or -1 on a bad argument. */
extern "C" long dg_expert_pack_slab(int which, int rows, int cols, unsigned char* out,
                                    long out_bytes) {
    if (out == nullptr || rows <= 0 || cols <= 0 || cols % dg_expert::kGranK != 0)
        return -1;
    const int blocks = cols / dg_expert::kGranK;
    const size_t need =
        which == 0 ? static_cast<size_t>(rows) * blocks * dg_expert::kGgmlMxfp4BytesPer32
        : which == 2
            ? static_cast<size_t>(rows) * blocks * dg_expert::kGgmlQ8_0BytesPer32
            : static_cast<size_t>(rows) * cols / 2 + static_cast<size_t>(rows) * blocks;
    if (out_bytes < static_cast<long>(need))
        return -1;
    std::vector<float> src(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            src[static_cast<size_t>(r) * cols + c] = dg_expert::value_at(
                0xB0ULL, 0ULL, static_cast<uint64_t>(r), static_cast<uint64_t>(c));
    if (which == 0) {
        std::vector<uint8_t> slab(need, 0);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < blocks; ++b)
                dg_expert::pack_mxfp4_ggml_block(
                    src.data() + static_cast<size_t>(r) * cols + b * dg_expert::kGranK,
                    slab.data() + (static_cast<size_t>(r) * blocks + b) *
                                      dg_expert::kGgmlMxfp4BytesPer32);
        std::memcpy(out, slab.data(), need);
        return static_cast<long>(need);
    }
    if (which == 2) {
        /* Q8_0 slab for the second mmq arm, same fp32 source. */
        std::vector<uint8_t> q8(need, 0);
        dg_expert::pack_q8_0_ggml_slab(q8.data(), src.data(), rows, cols);
        std::memcpy(out, q8.data(), need);
        return static_cast<long>(need);
    }
    if (which == 1) {
        uint8_t* data = out;
        uint8_t* sf = out + static_cast<size_t>(rows) * cols / 2;
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < blocks; ++b) {
                uint8_t dst[dg_expert::kGranK / 2];
                sf[static_cast<size_t>(r) * blocks + b] = dg_expert::quantize_mxfp4_block(
                    src.data() + static_cast<size_t>(r) * cols + b * dg_expert::kGranK,
                    dg_expert::kGranK, dst);
                std::memcpy(data + (static_cast<size_t>(r) * blocks + b) * (dg_expert::kGranK / 2),
                            dst, sizeof(dst));
            }
        return static_cast<long>(need);
    }
    return -1;
}

/* Build one expert weight slab for each arm from the SAME fp32 source. */
extern "C" int dg_expert_slab_md5(int which, int rows, int cols, char* out, int out_cap) {
    if (out == nullptr || out_cap < 40)
        return 1;
    if (which == 4) {
        /* Q8_0 slab digest, so the second mmq arm is tied to its input too. */
        if (rows <= 0 || cols <= 0 || cols % dg_expert::kGranK != 0)
            return 1;
        const int qb = cols / dg_expert::kGranK;
        std::vector<uint8_t> q8(static_cast<size_t>(rows) * qb * dg_expert::kGgmlQ8_0BytesPer32, 0);
        std::vector<float> qsrc(static_cast<size_t>(rows) * cols);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                qsrc[static_cast<size_t>(r) * cols + c] = dg_expert::value_at(
                    0xB0ULL, 0ULL, static_cast<uint64_t>(r), static_cast<uint64_t>(c));
        dg_expert::pack_q8_0_ggml_slab(q8.data(), qsrc.data(), rows, cols);
        const std::string qhex = md5_hex(q8);
        std::snprintf(out, static_cast<size_t>(out_cap), "%s", qhex.c_str());
        return 0;
    }
    if (which == 2) {
        /* RFC 1321 known-answer test: md5(abc) must be the published digest.
         * Without this the slab digests would only be self-consistent. */
        const std::vector<uint8_t> abc = {97, 98, 99};
        const std::string hex = md5_hex(abc);
        std::snprintf(out, static_cast<size_t>(out_cap), "%s", hex.c_str());
        return hex == "900150983cd24fb0d6963f7d28e17f72" ? 0 : 3;
    }
    if (rows <= 0 || cols <= 0 || cols % dg_expert::kGranK != 0)
        return 1;
    const int blocks = cols / dg_expert::kGranK;
    std::vector<float> src(static_cast<size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            src[static_cast<size_t>(r) * cols + c] =
                dg_expert::value_at(0xB0ULL, 0ULL, static_cast<uint64_t>(r), static_cast<uint64_t>(c));
    if (which == 0) {
        /* mmq arm: the ggml MXFP4 slab, 17 bytes per 32 elements. */
        std::vector<uint8_t> slab(static_cast<size_t>(rows) * blocks * dg_expert::kGgmlMxfp4BytesPer32, 0);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < blocks; ++b)
                dg_expert::pack_mxfp4_ggml_block(
                    src.data() + static_cast<size_t>(r) * cols + b * dg_expert::kGranK,
                    slab.data() + (static_cast<size_t>(r) * blocks + b) *
                                      dg_expert::kGgmlMxfp4BytesPer32);
        const std::string hex = md5_hex(slab);
        std::snprintf(out, static_cast<size_t>(out_cap), "%s", hex.c_str());
        return 0;
    }
    if (which == 1) {
        /* DeepGEMM arm: E2M1 packed pairs plus one E8M0 per 32 elements. */
        const size_t data_bytes = static_cast<size_t>(rows) * cols / 2;
        std::vector<uint8_t> data(data_bytes, 0);
        std::vector<uint8_t> sf(static_cast<size_t>(rows) * blocks, 1);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < blocks; ++b) {
                uint8_t dst[dg_expert::kGranK / 2];
                sf[static_cast<size_t>(r) * blocks + b] = dg_expert::quantize_mxfp4_block(
                    src.data() + static_cast<size_t>(r) * cols + b * dg_expert::kGranK,
                    dg_expert::kGranK, dst);
                std::memcpy(data.data() + (static_cast<size_t>(r) * blocks + b) * (dg_expert::kGranK / 2),
                            dst, sizeof(dst));
            }
        std::vector<uint8_t> both = data;
        both.insert(both.end(), sf.begin(), sf.end());
        const std::string hex = md5_hex(both);
        std::snprintf(out, static_cast<size_t>(out_cap), "%s", hex.c_str());
        return 0;
    }
    return 2;
}
