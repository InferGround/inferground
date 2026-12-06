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

extern "C" __global__ void _load_kv_index_kernel(int* kv_index, const int* kv_index_offset_len, int n);
extern "C" __global__ void __launch_bounds__(128, 1) _load_kv_index_kernel(int* kv_index, const int* kv_index_offset_len, int n) {
  int index[8];
  cudaGridDependencySynchronize();
  int offset = kv_index_offset_len[(((int64_t)((int)blockIdx.x)) * (int64_t)2)];
  int length = kv_index_offset_len[((((int64_t)((int)blockIdx.x)) * (int64_t)2) + (int64_t)1)];
  for (int i = 0; i < 2; ++i) {
    #pragma unroll
    for (int i_1 = 0; i_1 < 2; ++i_1) {
      int broadcast_var = 0;
      int broadcast_var_1 = 64;
      int broadcast_var_2 = 64;
      int broadcast_var_3 = 64;
      int broadcast_var_4 = 64;
      int4 __1;
        int4 v_ = make_int4(((offset >> 6) * 64), ((offset >> 6) * 64), ((offset >> 6) * 64), ((offset >> 6) * 64));
        int4 __2;
        ushort4 __3;
          int4 v__1 = make_int4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
          int4 __4;
            int4 v__2 = make_int4((((((int)threadIdx.x) * 4) + offset))+(1*0), (((((int)threadIdx.x) * 4) + offset))+(1*1), (((((int)threadIdx.x) * 4) + offset))+(1*2), (((((int)threadIdx.x) * 4) + offset))+(1*3));
            int4 v__3 = make_int4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
            __4.x = (v__2.x%v__3.x);
            __4.y = (v__2.y%v__3.y);
            __4.z = (v__2.z%v__3.z);
            __4.w = (v__2.w%v__3.w);
          __3.x = (v__1.x<=__4.x);
          __3.y = (v__1.y<=__4.y);
          __3.z = (v__1.z<=__4.z);
          __3.w = (v__1.w<=__4.w);
        int4 __5;
          int4 v__4 = make_int4((((((int)threadIdx.x) * 4) + offset))+(1*0), (((((int)threadIdx.x) * 4) + offset))+(1*1), (((((int)threadIdx.x) * 4) + offset))+(1*2), (((((int)threadIdx.x) * 4) + offset))+(1*3));
          int4 v__5 = make_int4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2);
          __5.x = (v__4.x%v__5.x);
          __5.y = (v__4.y%v__5.y);
          __5.z = (v__4.z%v__5.z);
          __5.w = (v__4.w%v__5.w);
        int4 __6;
          int4 __7;
            int4 v__6 = make_int4((((((int)threadIdx.x) * 4) + offset))+(1*0), (((((int)threadIdx.x) * 4) + offset))+(1*1), (((((int)threadIdx.x) * 4) + offset))+(1*2), (((((int)threadIdx.x) * 4) + offset))+(1*3));
            int4 v__7 = make_int4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3);
            __7.x = (v__6.x%v__7.x);
            __7.y = (v__6.y%v__7.y);
            __7.z = (v__6.z%v__7.z);
            __7.w = (v__6.w%v__7.w);
          int4 v__8 = make_int4(broadcast_var_4, broadcast_var_4, broadcast_var_4, broadcast_var_4);
          __6.x = (__7.x+v__8.x);
          __6.y = (__7.y+v__8.y);
          __6.z = (__7.z+v__8.z);
          __6.w = (__7.w+v__8.w);
        __2.x = (bool(__3.x)?__5.x:__6.x);
        __2.y = (bool(__3.y)?__5.y:__6.y);
        __2.z = (bool(__3.z)?__5.z:__6.z);
        __2.w = (bool(__3.w)?__5.w:__6.w);
        __1.x = (v_.x+__2.x);
        __1.y = (v_.y+__2.y);
        __1.z = (v_.z+__2.z);
        __1.w = (v_.w+__2.w);
      *(int4*)(index + (i_1 * 4)) = __1;
    }
    #pragma unroll
    for (int i_2 = 0; i_2 < 8; ++i_2) {
      int condval;
      if ((((((i * 1024) + ((i_2 >> 2) * 512)) + (((int)threadIdx.x) * 4)) + (i_2 & 3)) < length)) {
        condval = index[i_2];
      } else {
        condval = -1;
      }
      index[i_2] = condval;
    }
    #pragma unroll
    for (int i_3 = 0; i_3 < 2; ++i_3) {
      if ((((i * 256) + (i_3 * 128)) + ((int)threadIdx.x)) < 375) {
        *(int4*)(kv_index + ((((((int64_t)((int)blockIdx.x)) * (int64_t)1500) + (((int64_t)i) * (int64_t)1024)) + (((int64_t)i_3) * (int64_t)512)) + (((int64_t)((int)threadIdx.x)) * (int64_t)4))) = *(int4*)(index + (i_3 * 4));
      }
    }
  }
}

