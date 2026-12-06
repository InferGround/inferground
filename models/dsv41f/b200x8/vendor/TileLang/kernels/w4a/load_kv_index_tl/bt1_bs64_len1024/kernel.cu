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

extern "C" __global__ void _load_kv_index_kernel(const int* flatten_block_tables, int* kv_index, const int* kv_index_offset_len, int n, int num_blocks);
extern "C" __global__ void __launch_bounds__(128, 1) _load_kv_index_kernel(const int* flatten_block_tables, int* kv_index, const int* kv_index_offset_len, int n, int num_blocks) {
  int pos[8];
  int block_table_index[8];
  int index[8];
  cudaGridDependencySynchronize();
  int offset = kv_index_offset_len[(((int64_t)((int)blockIdx.x)) * (int64_t)2)];
  int length = kv_index_offset_len[((((int64_t)((int)blockIdx.x)) * (int64_t)2) + (int64_t)1)];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int4 __1;
      int4 __2;
        int4 v_ = make_int4((((i * 512) + (((int)threadIdx.x) * 4)))+(1*0), (((i * 512) + (((int)threadIdx.x) * 4)))+(1*1), (((i * 512) + (((int)threadIdx.x) * 4)))+(1*2), (((i * 512) + (((int)threadIdx.x) * 4)))+(1*3));
        int4 v__1 = make_int4(length, length, length, length);
        __2.x = min(v_.x, v__1.x);
        __2.y = min(v_.y, v__1.y);
        __2.z = min(v_.z, v__1.z);
        __2.w = min(v_.w, v__1.w);
      int4 v__2 = make_int4(offset, offset, offset, offset);
      __1.x = (__2.x+v__2.x);
      __1.y = (__2.y+v__2.y);
      __1.z = (__2.z+v__2.z);
      __1.w = (__2.w+v__2.w);
    *(int4*)(pos + (i * 4)) = __1;
    int broadcast_var = 0;
    int broadcast_var_1 = 64;
    int broadcast_var_2 = 64;
    int broadcast_var_3 = 64;
    int broadcast_var_4 = 1;
    int4 __3;
    ushort4 __4;
      int4 v__3 = make_int4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
      int4 __5;
        int4 v__4 = *(int4*)(pos + (i * 4));
        int4 v__5 = make_int4(broadcast_var_1, broadcast_var_1, broadcast_var_1, broadcast_var_1);
        __5.x = (v__4.x%v__5.x);
        __5.y = (v__4.y%v__5.y);
        __5.z = (v__4.z%v__5.z);
        __5.w = (v__4.w%v__5.w);
      __4.x = (v__3.x<=__5.x);
      __4.y = (v__3.y<=__5.y);
      __4.z = (v__3.z<=__5.z);
      __4.w = (v__3.w<=__5.w);
    int4 __6;
      int4 v__6 = *(int4*)(pos + (i * 4));
      int4 v__7 = make_int4(broadcast_var_2, broadcast_var_2, broadcast_var_2, broadcast_var_2);
      __6.x = (v__6.x/v__7.x);
      __6.y = (v__6.y/v__7.y);
      __6.z = (v__6.z/v__7.z);
      __6.w = (v__6.w/v__7.w);
    int4 __7;
      int4 __8;
        int4 v__8 = *(int4*)(pos + (i * 4));
        int4 v__9 = make_int4(broadcast_var_3, broadcast_var_3, broadcast_var_3, broadcast_var_3);
        __8.x = (v__8.x/v__9.x);
        __8.y = (v__8.y/v__9.y);
        __8.z = (v__8.z/v__9.z);
        __8.w = (v__8.w/v__9.w);
      int4 v__10 = make_int4(broadcast_var_4, broadcast_var_4, broadcast_var_4, broadcast_var_4);
      __7.x = (__8.x-v__10.x);
      __7.y = (__8.y-v__10.y);
      __7.z = (__8.z-v__10.z);
      __7.w = (__8.w-v__10.w);
    __3.x = (bool(__4.x)?__6.x:__7.x);
    __3.y = (bool(__4.y)?__6.y:__7.y);
    __3.z = (bool(__4.z)?__6.z:__7.z);
    __3.w = (bool(__4.w)?__6.w:__7.w);
    *(int4*)(block_table_index + (i * 4)) = __3;
  }
  #pragma unroll
  for (int i_1 = 0; i_1 < 8; ++i_1) {
    if (((((i_1 >> 2) * 512) + (((int)threadIdx.x) * 4)) + (i_1 & 3)) < length) {
      int condval;
      if (((0 <= block_table_index[i_1]) && (block_table_index[i_1] < num_blocks))) {
        condval = flatten_block_tables[block_table_index[((int64_t)i_1)]];
      } else {
        condval = 0;
      }
      index[i_1] = condval;
    }
  }
  #pragma unroll
  for (int i_2 = 0; i_2 < 2; ++i_2) {
    int broadcast_var_5 = 64;
    int broadcast_var_6 = 0;
    int broadcast_var_7 = 64;
    int broadcast_var_8 = 64;
    int broadcast_var_9 = 64;
    int broadcast_var_10 = 64;
    int4 __9;
      int4 __10;
        int4 v__11 = *(int4*)(index + (i_2 * 4));
        int4 v__12 = make_int4(broadcast_var_5, broadcast_var_5, broadcast_var_5, broadcast_var_5);
        __10.x = (v__11.x*v__12.x);
        __10.y = (v__11.y*v__12.y);
        __10.z = (v__11.z*v__12.z);
        __10.w = (v__11.w*v__12.w);
      int4 __11;
      ushort4 __12;
        int4 v__13 = make_int4(broadcast_var_6, broadcast_var_6, broadcast_var_6, broadcast_var_6);
        int4 __13;
          int4 v__14 = *(int4*)(pos + (i_2 * 4));
          int4 v__15 = make_int4(broadcast_var_7, broadcast_var_7, broadcast_var_7, broadcast_var_7);
          __13.x = (v__14.x%v__15.x);
          __13.y = (v__14.y%v__15.y);
          __13.z = (v__14.z%v__15.z);
          __13.w = (v__14.w%v__15.w);
        __12.x = (v__13.x<=__13.x);
        __12.y = (v__13.y<=__13.y);
        __12.z = (v__13.z<=__13.z);
        __12.w = (v__13.w<=__13.w);
      int4 __14;
        int4 v__16 = *(int4*)(pos + (i_2 * 4));
        int4 v__17 = make_int4(broadcast_var_8, broadcast_var_8, broadcast_var_8, broadcast_var_8);
        __14.x = (v__16.x%v__17.x);
        __14.y = (v__16.y%v__17.y);
        __14.z = (v__16.z%v__17.z);
        __14.w = (v__16.w%v__17.w);
      int4 __15;
        int4 __16;
          int4 v__18 = *(int4*)(pos + (i_2 * 4));
          int4 v__19 = make_int4(broadcast_var_9, broadcast_var_9, broadcast_var_9, broadcast_var_9);
          __16.x = (v__18.x%v__19.x);
          __16.y = (v__18.y%v__19.y);
          __16.z = (v__18.z%v__19.z);
          __16.w = (v__18.w%v__19.w);
        int4 v__20 = make_int4(broadcast_var_10, broadcast_var_10, broadcast_var_10, broadcast_var_10);
        __15.x = (__16.x+v__20.x);
        __15.y = (__16.y+v__20.y);
        __15.z = (__16.z+v__20.z);
        __15.w = (__16.w+v__20.w);
      __11.x = (bool(__12.x)?__14.x:__15.x);
      __11.y = (bool(__12.y)?__14.y:__15.y);
      __11.z = (bool(__12.z)?__14.z:__15.z);
      __11.w = (bool(__12.w)?__14.w:__15.w);
      __9.x = (__10.x+__11.x);
      __9.y = (__10.y+__11.y);
      __9.z = (__10.z+__11.z);
      __9.w = (__10.w+__11.w);
    *(int4*)(index + (i_2 * 4)) = __9;
  }
  #pragma unroll
  for (int i_3 = 0; i_3 < 8; ++i_3) {
    int condval_1;
    if ((((((i_3 >> 2) * 512) + (((int)threadIdx.x) * 4)) + (i_3 & 3)) < length)) {
      condval_1 = index[i_3];
    } else {
      condval_1 = -1;
    }
    index[i_3] = condval_1;
  }
  #pragma unroll
  for (int i_4 = 0; i_4 < 2; ++i_4) {
    *(int4*)(kv_index + (((((int64_t)((int)blockIdx.x)) * (int64_t)1024) + (((int64_t)i_4) * (int64_t)512)) + (((int64_t)((int)threadIdx.x)) * (int64_t)4))) = *(int4*)(index + (i_4 * 4));
  }
}

