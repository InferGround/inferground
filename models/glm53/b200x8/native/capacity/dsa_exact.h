// The deterministic selection (smaller index first among equal scores); the sealed buffer ABI is shared.
#ifndef GLM53_CAPACITY_DSA_EXACT_H
#define GLM53_CAPACITY_DSA_EXACT_H
#include "dsa_select.h"
#ifdef __cplusplus
extern "C" {
#endif
int glm53_capacity_exact_select_preload(int rank);
int glm53_capacity_dsa_select_exact(const Glm53DsaSelect* args);
const char* glm53_capacity_exact_select_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
