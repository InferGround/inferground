// HY4F R4 W1 measurement-only C ABI. No production forward path uses it.
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
int hy4f_r4_create(int groups, const int* rows, int n, int k,
                   const void* a, const void* b, const float* sa, const float* sb,
                   void* output, void** plan);
int hy4f_r4_run(void* plan, void* stream);
int hy4f_r4_run_many(void* plan, void* stream, int repetitions);
int hy4f_r4_destroy(void* plan);
size_t hy4f_r4_bytes(void* plan);
const char* hy4f_r4_error(void);
#ifdef __cplusplus
}
#endif
