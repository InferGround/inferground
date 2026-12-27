// Independent deterministic FlashInfer profile; the sealed buffer ABI is shared.
#ifndef GLM53F_CAPACITY_DSA_EXACT_H
#define GLM53F_CAPACITY_DSA_EXACT_H
#include "dsa_select.h"
#ifdef __cplusplus
extern "C" {
#endif
int glm53f_capacity_exact_select_preload(int rank);
int glm53f_capacity_dsa_select_exact(const Glm53fDsaSelect* args);
const char* glm53f_capacity_exact_select_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
