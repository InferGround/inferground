// GLM53F R4 W1 measurement-only C ABI. No production forward path uses it.
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
int glm53f_r4_create(int groups, const int* rows, int n, int k,
                   const void* a, const void* b, const float* sa, const float* sb,
                   void* output, void** plan);
int glm53f_r4_run(void* plan, void* stream);
int glm53f_r4_run_many(void* plan, void* stream, int repetitions);
int glm53f_r4_destroy(void* plan);
size_t glm53f_r4_bytes(void* plan);
const char* glm53f_r4_error(void);
#ifdef __cplusplus
}
#endif
