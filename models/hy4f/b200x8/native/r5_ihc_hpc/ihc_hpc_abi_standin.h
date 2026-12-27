// SPDX-License-Identifier: Apache-2.0
// The controls and records of ihc_hpc_abi_standin.cc (stand-ins for hpc-ops' four iHC launch
// functions and for the CUDA runtime calls the shell makes), read by ihc_hpc_abi_test.c.
// Host code only; nothing here touches a GPU. English-only code (gate: scripts/check-code-english.sh).
#ifndef HY4F_IHC_HPC_ABI_STANDIN_H
#define HY4F_IHC_HPC_ABI_STANDIN_H

#ifdef __cplusplus
extern "C" {
#endif

enum standin_entry { STANDIN_NONE, STANDIN_PRE, STANDIN_POST, STANDIN_POST_PRE, STANDIN_HEAD };

/* The arguments of the last hpc::iHC call, in the order of iHC.h's signature. */
struct standin_call {
    int entry;
    const void *pointer[11]; /* the device pointers, in signature order */
    int pointers;
    const void *stream;
    const void *rms_weight; /* pre, post_pre, head */
    const void *scratch;    /* post_pre */
    int num_batch, hc_mult, hidden_dim;
    float norm_eps, hc_eps, magnitude, rms_eps;
    int cast_bfloat_for_norm, use_pdl;
};

struct standin_state {
    int calls;                 /* hpc::iHC launch functions called */
    struct standin_call last;  /* the last of them */
    int last_error;            /* the runtime's last error of the calling thread */
    int launch_error;          /* the error the next launch function records (0: none) */
    int device;                /* cudaGetDevice's device */
    int get_device_error;      /* cudaGetDevice's error (0: none) */
    int attribute_error_device;/* the device whose attribute query fails (-1: none) */
    int sm_count[8];           /* cudaDevAttrMultiProcessorCount per device */
    int attribute_queries;     /* cudaDeviceGetAttribute calls */
    int get_last_calls;        /* cudaGetLastError calls */
};

extern struct standin_state standin;

/* hpc::get_sm_count as the library resolves it (the shell's definition). */
int standin_hpc_get_sm_count(void);

#ifdef __cplusplus
}
#endif

#endif
