// SPDX-License-Identifier: MIT
#ifndef DS_PRO_WO_A_BMM_H
#define DS_PRO_WO_A_BMM_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct DsProWoABmm;
struct DsProWoASpan { void* data; uint64_t bytes; };
struct DsProWoABmmBuffers {
    struct DsProWoASpan a;   // [M,16,4096] FP8, contiguous
    struct DsProWoASpan sa;  // [16,8,align4(M)] I32, contiguous
    struct DsProWoASpan b;   // [16,1024,4096] FP8, contiguous
    struct DsProWoASpan sb;  // [16,8,1024] I32, contiguous
    struct DsProWoASpan d;   // [M,16,1024] BF16, contiguous
};
int ds_pro_wo_a_bmm_validate(uint32_t rows, const struct DsProWoABmmBuffers* buffers);
int ds_pro_wo_a_bmm_open(struct DsProWoABmm** out, const void* cubin, size_t size);
int ds_pro_wo_a_bmm_enqueue(struct DsProWoABmm* module, uint32_t rows,
                           const struct DsProWoABmmBuffers* buffers, void* stream);
int ds_pro_wo_a_bmm_close(struct DsProWoABmm* module);

#ifdef __cplusplus
}
#endif
#endif
