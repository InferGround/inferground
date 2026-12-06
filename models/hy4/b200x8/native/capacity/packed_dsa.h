#ifndef HY4_CAPACITY_PACKED_DSA_H
#define HY4_CAPACITY_PACKED_DSA_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Metadata must be derived from a validated owner plan and remain immutable
 * until completion. These entry points do not validate arbitrary GPU indices. */
typedef struct {
    void *data;
    uint64_t bytes;
} Hy4DsaBuffer;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t model_context;
    uint32_t cache_tokens;
    uint32_t reserved;
    Hy4DsaBuffer projection;
    Hy4DsaBuffer cache;
    Hy4DsaBuffer locations;
    Hy4DsaBuffer positions;
    Hy4DsaBuffer gamma;
    Hy4DsaBuffer beta;
    Hy4DsaBuffer rope;
} Hy4DsaK;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t model_context;
    Hy4DsaBuffer query;
    Hy4DsaBuffer gates;
    Hy4DsaBuffer positions;
    Hy4DsaBuffer rope;
    Hy4DsaBuffer query_fp8;
    Hy4DsaBuffer weights_f32;
} Hy4DsaQ;

enum { HY4_DSA_GEOMETRY = -1001, HY4_DSA_EXTENT = -1002, HY4_DSA_ALIAS = -1003 };
int hy4_capacity_dsa_k_preload(int rank);
int hy4_capacity_dsa_q_preload(int rank);
int hy4_capacity_dsa_k(const Hy4DsaK *args);
int hy4_capacity_dsa_q(const Hy4DsaQ *args);

#ifdef __cplusplus
}
#endif

static inline int hy4_dsa_extent(Hy4DsaBuffer buffer, uint64_t required, uint64_t alignment) {
    const uintptr_t base = (uintptr_t)buffer.data;
    return base != 0 && base % alignment == 0 && buffer.bytes >= required
        && buffer.bytes <= UINTPTR_MAX - base;
}

static inline int hy4_dsa_overlap(Hy4DsaBuffer a, Hy4DsaBuffer b) {
    return (uintptr_t)a.data < (uintptr_t)b.data + b.bytes
        && (uintptr_t)b.data < (uintptr_t)a.data + a.bytes;
}
#endif
