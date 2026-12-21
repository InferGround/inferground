#ifndef IG_MIMO26F_CAPACITY_PACKED_DSA_H
#define IG_MIMO26F_CAPACITY_PACKED_DSA_H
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
} Mimo26fDsaBuffer;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t model_context;
    uint32_t cache_tokens;
    uint32_t reserved;
    Mimo26fDsaBuffer projection;
    Mimo26fDsaBuffer cache;
    Mimo26fDsaBuffer locations;
    Mimo26fDsaBuffer positions;
    Mimo26fDsaBuffer gamma;
    Mimo26fDsaBuffer beta;
    Mimo26fDsaBuffer rope;
} Mimo26fDsaK;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t model_context;
    Mimo26fDsaBuffer query;
    Mimo26fDsaBuffer gates;
    Mimo26fDsaBuffer positions;
    Mimo26fDsaBuffer rope;
    Mimo26fDsaBuffer query_fp8;
    Mimo26fDsaBuffer weights_f32;
} Mimo26fDsaQ;

enum { IG_MIMO26F_DSA_GEOMETRY = -1001, IG_MIMO26F_DSA_EXTENT = -1002, IG_MIMO26F_DSA_ALIAS = -1003 };
int mimo26f_capacity_dsa_k_preload(int rank);
int mimo26f_capacity_dsa_q_preload(int rank);
int mimo26f_capacity_dsa_k(const Mimo26fDsaK *args);
int mimo26f_capacity_dsa_q(const Mimo26fDsaQ *args);

#ifdef __cplusplus
}
#endif

static inline int mimo26f_dsa_extent(Mimo26fDsaBuffer buffer, uint64_t required, uint64_t alignment) {
    const uintptr_t base = (uintptr_t)buffer.data;
    return base != 0 && base % alignment == 0 && buffer.bytes >= required
        && buffer.bytes <= UINTPTR_MAX - base;
}

static inline int mimo26f_dsa_overlap(Mimo26fDsaBuffer a, Mimo26fDsaBuffer b) {
    return (uintptr_t)a.data < (uintptr_t)b.data + b.bytes
        && (uintptr_t)b.data < (uintptr_t)a.data + a.bytes;
}
#endif
