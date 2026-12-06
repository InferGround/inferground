#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/copy_sm90.h>
#include <tl_templates/cuda/copy_sm100.h>
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _replace_input_embeds_kernel(const bfloat16_t* image_pad_embeds, const int* image_pad_token_ids, const int* image_token_offset, const bfloat16_t* images_embeds, bfloat16_t* input_embeds, const int* input_ids, int image_token_id, int img_tokens, int num_pad_tokens, int num_tokens);
extern "C" __global__ void __launch_bounds__(128, 1) _replace_input_embeds_kernel(const bfloat16_t* image_pad_embeds, const int* image_pad_token_ids, const int* image_token_offset, const bfloat16_t* images_embeds, bfloat16_t* input_embeds, const int* input_ids, int image_token_id, int img_tokens, int num_pad_tokens, int num_tokens) {
  int input_id = 0;
  bfloat16_t embed_buf[32];
  cudaGridDependencySynchronize();
  input_id = input_ids[((int64_t)((int)blockIdx.x))];
  if (input_id == image_token_id) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
      bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
      ulonglong4 condval;
      if (((1 <= image_token_offset[((int64_t)((int)blockIdx.x))]) && (image_token_offset[((int64_t)((int)blockIdx.x))] <= img_tokens))) {
        condval = tl::load_global_256(&(*(ulonglong4*)(images_embeds + ((((((int64_t)image_token_offset[((int64_t)((int)blockIdx.x))]) * (int64_t)4096) + (((int64_t)i) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)) - (int64_t)4096))));
      } else {
        condval = make_ulonglong4(tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var), tl::pack_bfloat16x4(broadcast_var, broadcast_var, broadcast_var, broadcast_var));
      }
      *(ulonglong4*)(embed_buf + (i * 16)) = condval;
    }
  }
  if (input_id == image_token_id) {
    #pragma unroll
    for (int i_1 = 0; i_1 < 2; ++i_1) {
      tl::store_global_256(&(*(ulonglong4*)(input_embeds + (((((int64_t)((int)blockIdx.x)) * (int64_t)4096) + (((int64_t)i_1) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)))), *(ulonglong4*)(embed_buf + (i_1 * 16)));
    }
  }
  for (int i_2 = 0; i_2 < num_pad_tokens; ++i_2) {
    if (input_id == image_pad_token_ids[((int64_t)i_2)]) {
      #pragma unroll
      for (int i_3 = 0; i_3 < 2; ++i_3) {
        *(ulonglong4*)(embed_buf + (i_3 * 16)) = tl::load_global_256(&(*(ulonglong4*)(image_pad_embeds + (((((int64_t)i_2) * (int64_t)4096) + (((int64_t)i_3) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)))));
      }
    }
    if (input_id == image_pad_token_ids[((int64_t)i_2)]) {
      #pragma unroll
      for (int i_4 = 0; i_4 < 2; ++i_4) {
        tl::store_global_256(&(*(ulonglong4*)(input_embeds + (((((int64_t)((int)blockIdx.x)) * (int64_t)4096) + (((int64_t)i_4) * (int64_t)2048)) + (((int64_t)((int)threadIdx.x)) * (int64_t)16)))), *(ulonglong4*)(embed_buf + (i_4 * 16)));
      }
    }
  }
}

