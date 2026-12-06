#ifndef GLM53_CAPACITY_MAIN_MLA_H
#define GLM53_CAPACITY_MAIN_MLA_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Positions and locations must come from the live owner's validated plan.
 * Explicit-stream storage and modules survive the final reader's completion. */
typedef struct {
    void *stream;
    uint32_t rows, model_context;
    Glm53DsaBuffer query, kv_projection, positions, rope;
} Glm53MainRope;
typedef struct {
    void *stream;
    uint32_t rows, reserved;
    Glm53DsaBuffer absorbed, query, output;
} Glm53MainConcat;
typedef struct {
    void *stream;
    uint32_t rows, cache_tokens, element_bytes, reserved;
    uint64_t latent_stride, rope_stride;
    Glm53DsaBuffer latent, rope, locations, cache, status;
} Glm53MainStore;
typedef struct {
    void *stream;
    uint32_t rows, cache_tokens, element_bytes, reserved;
    Glm53DsaBuffer locations, cache, output, status;
} Glm53MainGather;
enum { GLM53_MAIN_GEOMETRY = -1101, GLM53_MAIN_EXTENT = -1102,
       GLM53_MAIN_ALIAS = -1103, GLM53_MAIN_NOT_READY = -1104 };
int glm53_capacity_main_preload(int rank);
int glm53_capacity_main_rope(const Glm53MainRope *args);
int glm53_capacity_main_concat(const Glm53MainConcat *args);
int glm53_capacity_main_store(const Glm53MainStore *args);
int glm53_capacity_main_store_prechecked(const Glm53MainStore *args);
int glm53_capacity_main_gather(const Glm53MainGather *args);
int glm53_reference_main_rope(const Glm53MainRope *args);
int glm53_reference_main_concat(const Glm53MainConcat *args);
#ifdef __cplusplus
}
#endif
#endif
