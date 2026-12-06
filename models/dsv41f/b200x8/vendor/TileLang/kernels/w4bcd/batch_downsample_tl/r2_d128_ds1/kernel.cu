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

extern "C" __global__ void _batch_downsample_kernel(const int64_t* cu_seqlen, const int64_t* cu_seqlen_downsp, bfloat16_t* images_embeds_sum, const bfloat16_t* images_feature, const int64_t* images_id, const int64_t* images_spatial_crop, int num_downsampled_patch, int num_img, int num_patches);
extern "C" __global__ void __launch_bounds__(256, 1) _batch_downsample_kernel(const int64_t* cu_seqlen, const int64_t* cu_seqlen_downsp, bfloat16_t* images_embeds_sum, const bfloat16_t* images_feature, const int64_t* images_id, const int64_t* images_spatial_crop, int num_downsampled_patch, int num_img, int num_patches) {
  int image_id = 0;
  int downsp_id = 0;
  int culen = 0;
  int w = 0;
  int h = 0;
  int downsp_hid = 0;
  int downsp_wid = 0;
  float image_frag[4];
  int hid = 0;
  int wid = 0;
  float2 image_sum_frag_pack[1];
  float image_sum_frag[1];
  float valid_counts_inv = 0x0p+0f/*0.000000e+00*/;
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
  int downsp_w = ((w + 1) >> 1);
  int rmod = (downsp_id % downsp_w);
  int rdiv = (downsp_id / downsp_w);
  downsp_hid = ((((0 <= downsp_w) && (0 <= rmod)) || ((downsp_w < 0) && (rmod <= 0))) ? rdiv : (rdiv - 1));
  int rmod_1 = (downsp_id % downsp_w);
  downsp_wid = ((((0 <= downsp_w) && (0 <= rmod_1)) || ((downsp_w < 0) && (rmod_1 <= 0))) ? rmod_1 : (rmod_1 + downsp_w));
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      hid = ((downsp_hid * 2) + i);
      wid = ((downsp_wid * 2) + j);
      if ((hid < h) && (wid < w)) {
        bfloat16_t condval_4;
        if (((0 <= ((culen + (hid * w)) + wid)) && (((culen + (hid * w)) + wid) < num_patches))) {
          condval_4 = images_feature[((((((int64_t)culen) * (int64_t)128) + (((int64_t)(hid * w)) * (int64_t)128)) + (((int64_t)wid) * (int64_t)128)) + (((int64_t)((int)threadIdx.x)) & (int64_t)127))];
        } else {
          condval_4 = bfloat16_t(0x0p+0f/*0.000000e+00*/);
        }
        image_frag[((i * 2) + j)] = ((float)condval_4);
      } else {
        image_frag[((i * 2) + j)] = 0x0p+0f/*0.000000e+00*/;
      }
    }
  }
  float broadcast_var = 0x0p+0f/*0.000000e+00*/;
  image_sum_frag_pack[0] = make_float2(broadcast_var, broadcast_var);
  #pragma unroll
  for (int rv = 0; rv < 2; ++rv) {
    image_sum_frag_pack[0] = tl::add2(image_sum_frag_pack[0], *(float2*)(image_frag + (rv * 2)));
  }
  image_sum_frag[0] = ((image_sum_frag_pack[0]).x + (image_sum_frag_pack[0]).y);
  int valid_counts = (min(2, (h - (downsp_hid * 2))) * min(2, (w - (downsp_wid * 2))));
  valid_counts_inv = (0x1p+0f/*1.000000e+00*/ / ((float)valid_counts));
  if ((((int)threadIdx.x) >> 7) == 0) {
    images_embeds_sum[((((int64_t)((int)blockIdx.x)) * (int64_t)128) + (((int64_t)((int)threadIdx.x)) & (int64_t)127))] = ((bfloat16_t)(image_sum_frag[0] * valid_counts_inv));
  }
}

