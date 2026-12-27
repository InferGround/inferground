// SPDX-License-Identifier: Apache-2.0
// Stand-ins for the ABI test of the iHC shell (ihc_hpc_abi_test.c): hpc-ops' four launch
// functions, defined against hpc-ops' own iHC.h (so a call with another signature does not link),
// and the CUDA runtime calls the shell makes (cudaGetLastError, cudaPeekAtLastError,
// cudaGetErrorName, cudaGetDevice, cudaDeviceGetAttribute). They record their arguments and never
// touch a GPU; the test links no CUDA library. hpc::iHC::ihc_post_pre_scratch_floats is
// deliberately not defined: the shell must not call it (it returns 0 for T >= 2 x SM count).
// English-only code (gate: scripts/check-code-english.sh).
#include "ihc_hpc_abi_standin.h"

#include <cuda_runtime_api.h>

#include <initializer_list>

#include "src/iHC/iHC.h"

extern "C" {
struct standin_state standin;
}

namespace {

void record(int entry, std::initializer_list<const void *> pointers, cudaStream_t stream, int num_batch,
            int hc_mult, int hidden_dim) {
    standin_call &c = standin.last;
    c = standin_call{};
    c.entry = entry;
    for (const void *p : pointers) c.pointer[c.pointers++] = p;
    c.stream = stream;
    c.num_batch = num_batch;
    c.hc_mult = hc_mult;
    c.hidden_dim = hidden_dim;
    ++standin.calls;
    if (standin.launch_error) standin.last_error = standin.launch_error;
}

}  // namespace

namespace hpc {

// Declared in src/utils/utils.h; the shell defines it.
int get_sm_count();

namespace iHC {

void fuse_ihc_pre_async(__nv_bfloat16 *output_y_ptr, float *output_H_post_ptr, const __nv_bfloat16 *x_ptr,
                        const float *w_ptr, const float *hc_scale_ptr, const float *hc_base_ptr, int num_batch,
                        int hc_mult, int hidden_dim, float norm_eps, float hc_eps, float magnitude,
                        cudaStream_t stream, const __nv_bfloat16 *rms_weight_ptr, float rms_eps,
                        bool cast_bfloat_for_norm, bool use_pdl) {
    record(STANDIN_PRE, {output_y_ptr, output_H_post_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr}, stream,
           num_batch, hc_mult, hidden_dim);
    standin_call &c = standin.last;
    c.norm_eps = norm_eps;
    c.hc_eps = hc_eps;
    c.magnitude = magnitude;
    c.rms_weight = rms_weight_ptr;
    c.rms_eps = rms_eps;
    c.cast_bfloat_for_norm = cast_bfloat_for_norm;
    c.use_pdl = use_pdl;
}

void fuse_ihc_post_pre_async(__nv_bfloat16 *y_ptr, __nv_bfloat16 *z_ptr, float *H_post_out_ptr,
                             const __nv_bfloat16 *xa_ptr, const __nv_bfloat16 *residual_ptr,
                             const float *H_post_in_ptr, const float *w_ptr, const float *hc_scale_ptr,
                             const float *hc_base_ptr, int num_batch, int hc_mult, int hidden_dim, float norm_eps,
                             float hc_eps, float magnitude, float *scratch_ptr, cudaStream_t stream,
                             const __nv_bfloat16 *rms_weight_ptr, float rms_eps, bool cast_bfloat_for_norm,
                             bool use_pdl) {
    record(STANDIN_POST_PRE,
           {y_ptr, z_ptr, H_post_out_ptr, xa_ptr, residual_ptr, H_post_in_ptr, w_ptr, hc_scale_ptr, hc_base_ptr},
           stream, num_batch, hc_mult, hidden_dim);
    standin_call &c = standin.last;
    c.norm_eps = norm_eps;
    c.hc_eps = hc_eps;
    c.magnitude = magnitude;
    c.scratch = scratch_ptr;
    c.rms_weight = rms_weight_ptr;
    c.rms_eps = rms_eps;
    c.cast_bfloat_for_norm = cast_bfloat_for_norm;
    c.use_pdl = use_pdl;
}

void fuse_ihc_post_async(__nv_bfloat16 *output_ptr, const __nv_bfloat16 *x_ptr, const __nv_bfloat16 *residual_ptr,
                         const float *H_post_ptr, int num_batch, int hc_mult, int hidden_dim, cudaStream_t stream,
                         bool use_pdl) {
    // The real launch_post asks for the SM count when num_batch > 0; so does the stand-in.
    if (num_batch > 0) (void)hpc::get_sm_count();
    record(STANDIN_POST, {output_ptr, x_ptr, residual_ptr, H_post_ptr}, stream, num_batch, hc_mult, hidden_dim);
    standin.last.use_pdl = use_pdl;
}

void fuse_ihc_head_async(__nv_bfloat16 *output_ptr, const __nv_bfloat16 *x_ptr, const float *w_ptr,
                         const float *hc_scale_ptr, const float *hc_base_ptr, int num_batch, int hc_mult,
                         int hidden_dim, float norm_eps, float hc_eps, cudaStream_t stream,
                         const __nv_bfloat16 *rms_weight_ptr, float rms_eps, bool cast_bfloat_for_norm,
                         bool use_pdl) {
    record(STANDIN_HEAD, {output_ptr, x_ptr, w_ptr, hc_scale_ptr, hc_base_ptr}, stream, num_batch, hc_mult,
           hidden_dim);
    standin_call &c = standin.last;
    c.norm_eps = norm_eps;
    c.hc_eps = hc_eps;
    c.rms_weight = rms_weight_ptr;
    c.rms_eps = rms_eps;
    c.cast_bfloat_for_norm = cast_bfloat_for_norm;
    c.use_pdl = use_pdl;
}

}  // namespace iHC
}  // namespace hpc

extern "C" {

int standin_hpc_get_sm_count(void) { return hpc::get_sm_count(); }

cudaError_t CUDARTAPI cudaGetLastError(void) {
    ++standin.get_last_calls;
    const int rc = standin.last_error;
    standin.last_error = 0;
    return static_cast<cudaError_t>(rc);
}

cudaError_t CUDARTAPI cudaPeekAtLastError(void) { return static_cast<cudaError_t>(standin.last_error); }

const char *CUDARTAPI cudaGetErrorName(cudaError_t error) {
    return error == cudaSuccess ? "cudaSuccess" : "cudaErrorStandin";
}

cudaError_t CUDARTAPI cudaGetDevice(int *device) {
    if (standin.get_device_error) {
        standin.last_error = standin.get_device_error;
        return static_cast<cudaError_t>(standin.get_device_error);
    }
    *device = standin.device;
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaDeviceGetAttribute(int *value, enum cudaDeviceAttr attr, int device) {
    ++standin.attribute_queries;
    if (attr != cudaDevAttrMultiProcessorCount || device < 0 || device >= 8 ||
        device == standin.attribute_error_device) {
        standin.last_error = cudaErrorInvalidDevice;
        return cudaErrorInvalidDevice;
    }
    *value = standin.sm_count[device];
    return cudaSuccess;
}

}  // extern "C"
