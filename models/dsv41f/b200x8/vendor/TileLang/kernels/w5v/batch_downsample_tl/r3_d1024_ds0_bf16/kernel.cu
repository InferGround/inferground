#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void _batch_downsample_kernel(const int64_t* cu_seqlen, const int64_t* cu_seqlen_downsp, bfloat16_t* images_embeds, const bfloat16_t* images_feature, const int64_t* images_id, const int64_t* images_spatial_crop, int num_downsampled_patch, int num_img, int num_patches);
extern "C" __global__ void __launch_bounds__(256, 1) _batch_downsample_kernel(const int64_t* cu_seqlen, const int64_t* cu_seqlen_downsp, bfloat16_t* images_embeds, const bfloat16_t* images_feature, const int64_t* images_id, const int64_t* images_spatial_crop, int num_downsampled_patch, int num_img, int num_patches) {
  int image_id = 0;
  int downsp_id = 0;
  int culen = 0;
  int w = 0;
  int h = 0;
  int downsp_hid = 0;
  int downsp_wid = 0;
  bfloat16_t image_frag[36];
  int hid = 0;
  int wid = 0;
  cudaGridDependencySynchronize();
  image_id = ((int)images_id[((int64_t)((int)blockIdx.x))]);
  int64_t condval;
  if (((0 <= image_id) && (image_id <= num_img))) {
    condval = cu_seqlen_downsp[image_id];
  } else {
    condval = (int64_t)0;
  }
  downsp_id = ((int)(((int64_t)((int)blockIdx.x)) - condval));
  int64_t condval_1;
  if (((0 <= image_id) && (image_id <= num_img))) {
    condval_1 = cu_seqlen[image_id];
  } else {
    condval_1 = (int64_t)0;
  }
  culen = ((int)condval_1);
  int64_t condval_2;
  if (((0 <= image_id) && (image_id < num_img))) {
    condval_2 = images_spatial_crop[(((int64_t)image_id) * (int64_t)2)];
  } else {
    condval_2 = (int64_t)0;
  }
  w = ((int)condval_2);
  int64_t condval_3;
  if (((0 <= image_id) && (image_id < num_img))) {
    condval_3 = images_spatial_crop[((((int64_t)image_id) * (int64_t)2) + (int64_t)1)];
  } else {
    condval_3 = (int64_t)0;
  }
  h = ((int)condval_3);
  int downsp_w = (((w + 2) / 3) + (((w + 2) % 3) >> 31));
  int rmod = (downsp_id % downsp_w);
  int rdiv = (downsp_id / downsp_w);
  downsp_hid = ((((0 <= downsp_w) && (0 <= rmod)) || ((downsp_w < 0) && (rmod <= 0))) ? rdiv : (rdiv - 1));
  int rmod_1 = (downsp_id % downsp_w);
  downsp_wid = ((((0 <= downsp_w) && (0 <= rmod_1)) || ((downsp_w < 0) && (rmod_1 <= 0))) ? rmod_1 : (rmod_1 + downsp_w));
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      hid = ((downsp_hid * 3) + i);
      wid = ((downsp_wid * 3) + j);
      if ((hid < h) && (wid < w)) {
        bfloat16_t broadcast_var = bfloat16_t(0x0p+0f/*0.000000e+00*/);
        uint2 condval_4;
        if (((0 <= ((culen + (hid * w)) + wid)) && (((culen + (hid * w)) + wid) < num_patches))) {
          condval_4 = *(uint2*)(images_feature + ((((((int64_t)culen) * (int64_t)1024) + (((int64_t)(hid * w)) * (int64_t)1024)) + (((int64_t)wid) * (int64_t)1024)) + (((int64_t)((int)threadIdx.x)) * (int64_t)4)));
        } else {
          condval_4 = make_uint2(__pack_nv_bfloat162(broadcast_var, broadcast_var), __pack_nv_bfloat162(broadcast_var, broadcast_var));
        }
        *(uint2*)(image_frag + ((i * 12) + (j * 4))) = condval_4;
      } else {
        bfloat16_t broadcast_var_1 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
        *(uint2*)(image_frag + ((i * 12) + (j * 4))) = make_uint2(__pack_nv_bfloat162(broadcast_var_1, broadcast_var_1), __pack_nv_bfloat162(broadcast_var_1, broadcast_var_1));
      }
    }
  }
  for (int i_1 = 0; i_1 < 3; ++i_1) {
    for (int j_1 = 0; j_1 < 3; ++j_1) {
      #pragma unroll
      for (int i_2 = 0; i_2 < 4; ++i_2) {
        images_embeds[(((((((int64_t)((int)blockIdx.x)) * (int64_t)9216) + (((int64_t)((int)threadIdx.x)) * (int64_t)36)) + (((int64_t)i_2) * (int64_t)9)) + (((int64_t)i_1) * (int64_t)3)) + ((int64_t)j_1))] = image_frag[(((i_1 * 12) + (j_1 * 4)) + i_2)];
      }
    }
  }
}

