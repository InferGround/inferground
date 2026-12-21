// Independent deterministic FlashInfer profile; the sealed buffer ABI is shared.
#ifndef IG_MIMO26F_CAPACITY_DSA_EXACT_H
#define IG_MIMO26F_CAPACITY_DSA_EXACT_H
#include "dsa_select.h"
#ifdef __cplusplus
extern "C" {
#endif
int mimo26f_capacity_exact_select_preload(int rank);
int mimo26f_capacity_dsa_select_exact(const Mimo26fDsaSelect* args);
const char* mimo26f_capacity_exact_select_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
