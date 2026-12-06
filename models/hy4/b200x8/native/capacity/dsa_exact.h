// Independent deterministic FlashInfer profile; the sealed buffer ABI is shared.
#ifndef HY4_CAPACITY_DSA_EXACT_H
#define HY4_CAPACITY_DSA_EXACT_H
#include "dsa_select.h"
#ifdef __cplusplus
extern "C" {
#endif
int hy4_capacity_exact_select_preload(int rank);
int hy4_capacity_dsa_select_exact(const Hy4DsaSelect* args);
const char* hy4_capacity_exact_select_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
