#ifndef HY4F_CAPACITY_PACKED_DSA_H
#define HY4F_CAPACITY_PACKED_DSA_H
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
} Hy4fDsaBuffer;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t model_context;
    uint32_t cache_tokens;
    uint32_t reserved;
    Hy4fDsaBuffer projection;
    Hy4fDsaBuffer cache;
    Hy4fDsaBuffer locations;
    Hy4fDsaBuffer positions;
    Hy4fDsaBuffer gamma;
    Hy4fDsaBuffer beta;
    Hy4fDsaBuffer rope;
} Hy4fDsaK;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t model_context;
    Hy4fDsaBuffer query;
    Hy4fDsaBuffer gates;
    Hy4fDsaBuffer positions;
    Hy4fDsaBuffer rope;
    Hy4fDsaBuffer query_fp8;
    Hy4fDsaBuffer weights_f32;
} Hy4fDsaQ;

enum { HY4F_DSA_GEOMETRY = -1001, HY4F_DSA_EXTENT = -1002, HY4F_DSA_ALIAS = -1003 };
int hy4f_capacity_dsa_k_preload(int rank);
int hy4f_capacity_dsa_q_preload(int rank);
int hy4f_capacity_dsa_k(const Hy4fDsaK *args);
int hy4f_capacity_dsa_q(const Hy4fDsaQ *args);

#ifdef __cplusplus
}
#endif

static inline int hy4f_dsa_extent(Hy4fDsaBuffer buffer, uint64_t required, uint64_t alignment) {
    const uintptr_t base = (uintptr_t)buffer.data;
    return base != 0 && base % alignment == 0 && buffer.bytes >= required
        && buffer.bytes <= UINTPTR_MAX - base;
}

static inline int hy4f_dsa_overlap(Hy4fDsaBuffer a, Hy4fDsaBuffer b) {
    return (uintptr_t)a.data < (uintptr_t)b.data + b.bytes
        && (uintptr_t)b.data < (uintptr_t)a.data + a.bytes;
}
#endif
