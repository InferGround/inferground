#ifndef GLM53_CAPACITY_PACKED_DSA_H
#define GLM53_CAPACITY_PACKED_DSA_H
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
} Glm53DsaBuffer;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t model_context;
    uint32_t cache_tokens;
    uint32_t reserved;
    Glm53DsaBuffer projection;
    Glm53DsaBuffer cache;
    Glm53DsaBuffer locations;
    Glm53DsaBuffer positions;
    Glm53DsaBuffer gamma;
    Glm53DsaBuffer beta;
    Glm53DsaBuffer rope;
} Glm53DsaK;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t model_context;
    Glm53DsaBuffer query;
    Glm53DsaBuffer gates;
    Glm53DsaBuffer positions;
    Glm53DsaBuffer rope;
    Glm53DsaBuffer query_fp8;
    Glm53DsaBuffer weights_f32;
} Glm53DsaQ;

enum { GLM53_DSA_GEOMETRY = -1001, GLM53_DSA_EXTENT = -1002, GLM53_DSA_ALIAS = -1003 };
int glm53_capacity_dsa_k_preload(int rank);
int glm53_capacity_dsa_q_preload(int rank);
int glm53_capacity_dsa_k(const Glm53DsaK *args);
int glm53_capacity_dsa_q(const Glm53DsaQ *args);

#ifdef __cplusplus
}
#endif

static inline int glm53_dsa_extent(Glm53DsaBuffer buffer, uint64_t required, uint64_t alignment) {
    const uintptr_t base = (uintptr_t)buffer.data;
    return base != 0 && base % alignment == 0 && buffer.bytes >= required
        && buffer.bytes <= UINTPTR_MAX - base;
}

static inline int glm53_dsa_overlap(Glm53DsaBuffer a, Glm53DsaBuffer b) {
    return (uintptr_t)a.data < (uintptr_t)b.data + b.bytes
        && (uintptr_t)b.data < (uintptr_t)a.data + a.bytes;
}
#endif
