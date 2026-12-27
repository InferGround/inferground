#ifndef GLM53F_CAPACITY_PACKED_DSA_H
#define GLM53F_CAPACITY_PACKED_DSA_H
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
} Glm53fDsaBuffer;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t model_context;
    uint32_t cache_tokens;
    uint32_t reserved;
    Glm53fDsaBuffer projection;
    Glm53fDsaBuffer cache;
    Glm53fDsaBuffer locations;
    Glm53fDsaBuffer positions;
    Glm53fDsaBuffer gamma;
    Glm53fDsaBuffer beta;
    Glm53fDsaBuffer rope;
} Glm53fDsaK;

typedef struct {
    void *stream;
    uint32_t rows;
    uint32_t model_context;
    Glm53fDsaBuffer query;
    Glm53fDsaBuffer gates;
    Glm53fDsaBuffer positions;
    Glm53fDsaBuffer rope;
    Glm53fDsaBuffer query_fp8;
    Glm53fDsaBuffer weights_f32;
} Glm53fDsaQ;

enum { GLM53F_DSA_GEOMETRY = -1001, GLM53F_DSA_EXTENT = -1002, GLM53F_DSA_ALIAS = -1003 };
int glm53f_capacity_dsa_k_preload(int rank);
int glm53f_capacity_dsa_q_preload(int rank);
int glm53f_capacity_dsa_k(const Glm53fDsaK *args);
int glm53f_capacity_dsa_q(const Glm53fDsaQ *args);

#ifdef __cplusplus
}
#endif

static inline int glm53f_dsa_extent(Glm53fDsaBuffer buffer, uint64_t required, uint64_t alignment) {
    const uintptr_t base = (uintptr_t)buffer.data;
    return base != 0 && base % alignment == 0 && buffer.bytes >= required
        && buffer.bytes <= UINTPTR_MAX - base;
}

static inline int glm53f_dsa_overlap(Glm53fDsaBuffer a, Glm53fDsaBuffer b) {
    return (uintptr_t)a.data < (uintptr_t)b.data + b.bytes
        && (uintptr_t)b.data < (uintptr_t)a.data + a.bytes;
}
#endif
