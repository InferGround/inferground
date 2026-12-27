#ifndef GLM53F_CAPACITY_MAIN_MLA_H
#define GLM53F_CAPACITY_MAIN_MLA_H
#include "packed_dsa.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Positions and locations must come from the live owner's validated plan.
 * Explicit-stream storage and modules survive the final reader's completion. */
typedef struct {
    void *stream;
    uint32_t rows, model_context;
    Glm53fDsaBuffer query, kv_projection, positions, rope;
} Glm53fMainRope;
typedef struct {
    void *stream;
    uint32_t rows, reserved;
    Glm53fDsaBuffer absorbed, query, output;
} Glm53fMainConcat;
typedef struct {
    void *stream;
    uint32_t rows, cache_tokens, element_bytes, reserved;
    uint64_t latent_stride, rope_stride;
    Glm53fDsaBuffer latent, rope, locations, cache, status;
} Glm53fMainStore;
typedef struct {
    void *stream;
    uint32_t rows, cache_tokens, element_bytes, reserved;
    Glm53fDsaBuffer locations, cache, output, status;
} Glm53fMainGather;
enum { GLM53F_MAIN_GEOMETRY = -1101, GLM53F_MAIN_EXTENT = -1102,
       GLM53F_MAIN_ALIAS = -1103, GLM53F_MAIN_NOT_READY = -1104 };
int glm53f_capacity_main_preload(int rank);
int glm53f_capacity_main_rope(const Glm53fMainRope *args);
int glm53f_capacity_main_concat(const Glm53fMainConcat *args);
int glm53f_capacity_main_store(const Glm53fMainStore *args);
int glm53f_capacity_main_store_prechecked(const Glm53fMainStore *args);
int glm53f_capacity_main_gather(const Glm53fMainGather *args);
int glm53f_reference_main_rope(const Glm53fMainRope *args);
int glm53f_reference_main_concat(const Glm53fMainConcat *args);
#ifdef __cplusplus
}
#endif
#endif
