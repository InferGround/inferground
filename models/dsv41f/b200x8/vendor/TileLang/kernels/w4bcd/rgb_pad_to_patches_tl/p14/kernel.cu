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

extern "C" __global__ void _rgb_pad_to_patches_kernel(const int64_t* cu_raw_bytes, const int* cu_seqlens_vit, const uchar* image_raw_concat, const int* image_real_sizes, const int* images_spatial_crop, bfloat16_t* output, float mean, int num_imgs, float pad_color, float std, int total_patches, int64_t total_raw_bytes);
extern "C" __global__ void __launch_bounds__(128, 1) _rgb_pad_to_patches_kernel(const int64_t* cu_raw_bytes, const int* cu_seqlens_vit, const uchar* image_raw_concat, const int* image_real_sizes, const int* images_spatial_crop, bfloat16_t* output, float mean, int num_imgs, float pad_color, float std, int total_patches, int64_t total_raw_bytes) {
  int img_id = 0;
  int n_vit_w = 0;
  int n_vit_h = 0;
  int real_w = 0;
  int real_h = 0;
  int gap_w = 0;
  int gap_h = 0;
  int left = 0;
  int top = 0;
  int local_patch = 0;
  int tile_row = 0;
  int tile_col = 0;
  int64_t raw_base = (int64_t)0;
  int num_iters = 0;
  float pad_val = 0x0p+0f/*0.000000e+00*/;
  int elem_idx = 0;
  int c = 0;
  int ph = 0;
  int pw = 0;
  int pixel_row = 0;
  int pixel_col = 0;
  int src_row = 0;
  int src_col = 0;
  float float_val = 0x0p+0f/*0.000000e+00*/;
  int64_t src_offset = (int64_t)0;
  uchar raw_val = (uchar)0;
  img_id = 0;
  cudaGridDependencySynchronize();
  for (int k = 0; k < num_imgs; ++k) {
    if (cu_seqlens_vit[(((int64_t)k) + (int64_t)1)] <= ((int)blockIdx.x)) {
      img_id = (k + 1);
    }
  }
  int condval;
  if (((0 <= img_id) && (img_id < num_imgs))) {
    condval = images_spatial_crop[(((int64_t)img_id) * (int64_t)2)];
  } else {
    condval = 0;
  }
  n_vit_w = condval;
  int condval_1;
  if (((0 <= img_id) && (img_id < num_imgs))) {
    condval_1 = images_spatial_crop[((((int64_t)img_id) * (int64_t)2) + (int64_t)1)];
  } else {
    condval_1 = 0;
  }
  n_vit_h = condval_1;
  int condval_2;
  if (((0 <= img_id) && (img_id < num_imgs))) {
    condval_2 = image_real_sizes[(((int64_t)img_id) * (int64_t)2)];
  } else {
    condval_2 = 0;
  }
  real_w = condval_2;
  int condval_3;
  if (((0 <= img_id) && (img_id < num_imgs))) {
    condval_3 = image_real_sizes[((((int64_t)img_id) * (int64_t)2) + (int64_t)1)];
  } else {
    condval_3 = 0;
  }
  real_h = condval_3;
  gap_w = ((n_vit_w * 14) - real_w);
  gap_h = ((n_vit_h * 14) - real_h);
  left = (gap_w >> 1);
  if (((gap_w & 1) == 1) && (((gap_w & 3) >> 1) == 1)) {
    left = ((gap_w >> 1) + 1);
  }
  top = (gap_h >> 1);
  if (((gap_h & 1) == 1) && (((gap_h & 3) >> 1) == 1)) {
    top = ((gap_h >> 1) + 1);
  }
  int condval_4;
  if (((0 <= img_id) && (img_id <= num_imgs))) {
    condval_4 = cu_seqlens_vit[img_id];
  } else {
    condval_4 = 0;
  }
  local_patch = (((int)blockIdx.x) - condval_4);
  int rmod = (local_patch % n_vit_w);
  int rdiv = (local_patch / n_vit_w);
  tile_row = ((((0 <= n_vit_w) && (0 <= rmod)) || ((n_vit_w < 0) && (rmod <= 0))) ? rdiv : (rdiv - 1));
  int rmod_1 = (local_patch % n_vit_w);
  tile_col = ((((0 <= n_vit_w) && (0 <= rmod_1)) || ((n_vit_w < 0) && (rmod_1 <= 0))) ? rmod_1 : (rmod_1 + n_vit_w));
  int64_t condval_5;
  if (((0 <= img_id) && (img_id <= num_imgs))) {
    condval_5 = cu_raw_bytes[img_id];
  } else {
    condval_5 = (int64_t)0;
  }
  raw_base = condval_5;
  num_iters = 5;
  pad_val = (((pad_color / 0x1.fep+7f/*2.550000e+02*/) - mean) / std);
  for (int i = 0; i < num_iters; ++i) {
    elem_idx = ((i * 128) + ((int)threadIdx.x));
    if (elem_idx < 588) {
      c = ((elem_idx / 196) + ((elem_idx % 196) >> 31));
    }
    if (elem_idx < 588) {
      ph = (((196 & ((elem_idx % 196) >> 31)) + (elem_idx % 196)) / 14);
    }
    if (elem_idx < 588) {
      pw = ((14 & ((elem_idx % 14) >> 31)) + (elem_idx % 14));
    }
    if (elem_idx < 588) {
      pixel_row = ((tile_row * 14) + ph);
    }
    if (elem_idx < 588) {
      pixel_col = ((tile_col * 14) + pw);
    }
    if (elem_idx < 588) {
      src_row = (pixel_row - top);
    }
    if (elem_idx < 588) {
      src_col = (pixel_col - left);
    }
    if (elem_idx < 588) {
      float_val = pad_val;
    }
    if (elem_idx < 588) {
      if ((((0 <= src_row) && (src_row < real_h)) && (0 <= src_col)) && (src_col < real_w)) {
        src_offset = (((((((int64_t)src_row) * ((int64_t)real_w)) * (int64_t)3) + (((int64_t)src_col) * (int64_t)3)) + raw_base) + ((int64_t)c));
      }
    }
    if (elem_idx < 588) {
      if ((((0 <= src_row) && (src_row < real_h)) && (0 <= src_col)) && (src_col < real_w)) {
        uchar condval_6;
        if ((((int64_t)0 <= src_offset) && (src_offset < total_raw_bytes))) {
          condval_6 = image_raw_concat[src_offset];
        } else {
          condval_6 = (uchar)0;
        }
        raw_val = condval_6;
      }
    }
    if (elem_idx < 588) {
      if ((((0 <= src_row) && (src_row < real_h)) && (0 <= src_col)) && (src_col < real_w)) {
        float_val = (((((float)raw_val) / 0x1.fep+7f/*2.550000e+02*/) - mean) / std);
      }
    }
    if (elem_idx < 588) {
      if (0 <= pw) {
        if (pw < 14) {
          if (0 <= ph) {
            if (ph < 14) {
              if (0 <= c) {
                if (c < 3) {
                  output[((((((int64_t)((int)blockIdx.x)) * (int64_t)588) + (((int64_t)c) * (int64_t)196)) + (((int64_t)ph) * (int64_t)14)) + ((int64_t)pw))] = ((bfloat16_t)float_val);
                }
              }
            }
          }
        }
      }
    }
  }
}

