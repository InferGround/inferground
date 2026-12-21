// Verbatim original C ABI declarations; no mathematical kernel definition.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
extern "C" int mimo26f_act_quant_f32_dynamic(cudaStream_t stream, const float* x, uint8_t* q,
                                           float* s, uint32_t rows, uint32_t cols, uint32_t ue8m0);
extern "C" int mimo26f_r4_group_widen(void* raw_stream, const void* input, void* output, size_t values);
extern "C" int mimo26f_r4_group_widen_captured(void* raw_stream, const void* input, void* output, size_t values);
extern "C" int mimo26f_swiglu(cudaStream_t stream, const float* gate, const float* up, float* out,
                            size_t n);
extern "C" int mimo26f_add_in_place(cudaStream_t stream, float* dst, const float* src, size_t n);
extern "C" int mimo26f_rms_norm(cudaStream_t stream, const float* x, const float* w, float* out,
                              uint32_t rows, uint32_t width, float eps);
extern "C" int mimo26f_rope_interleaved(cudaStream_t stream, float* x, const float* cos,
                                      const float* sin, uint32_t rows, uint32_t row_len,
                                      uint32_t rope_offset);
extern "C" int mimo26f_narrow_f32_bf16(cudaStream_t stream, const float* x, uint16_t* out,
                                     size_t n);
extern "C" int mimo26f_fill_f32(cudaStream_t stream, float* dst, float value, size_t n);
extern "C" int mimo26f_kv_write_mla_params(cudaStream_t stream, unsigned char* blocks,
                                         const unsigned* table, unsigned table_stride,
                                         unsigned blocks_count, unsigned long long block_bytes,
                                         unsigned long long mla_region_bytes,
                                         unsigned per_token_mla, unsigned pass_bytes,
                                         unsigned scale_bytes, unsigned rot_bytes, unsigned layers,
                                         unsigned block_tokens, const unsigned* params,
                                         unsigned layer, const unsigned char* k_pass,
                                         const unsigned char* k_scale,
                                         const unsigned char* k_rot);
extern "C" int mimo26f_kv_write_indexer_params(cudaStream_t stream, unsigned char* blocks,
                                             const unsigned* table, unsigned table_stride,
                                             unsigned blocks_count,
                                             unsigned long long block_bytes,
                                             unsigned long long mla_region_bytes,
                                             unsigned row_bytes, unsigned full_layers,
                                             unsigned block_tokens, const unsigned* params,
                                             unsigned full_index, const unsigned char* row);
extern "C" int mimo26f_kv_read_mla(cudaStream_t stream, const unsigned char* blocks,
                                 const unsigned* table, unsigned table_stride,
                                 unsigned blocks_count, unsigned long long block_bytes,
                                 unsigned long long mla_region_bytes, unsigned per_token_mla,
                                 unsigned pass_bytes, unsigned scale_bytes, unsigned rot_bytes,
                                 unsigned layers, unsigned block_tokens, unsigned req,
                                 unsigned layer, unsigned pos, unsigned char* k_pass,
                                 unsigned char* k_scale, unsigned char* k_rot);
extern "C" int mimo26f_r4_indexer_prepare_k(cudaStream_t stream, const float* hidden,
                                          const float* wk, const float* k_norm_w,
                                          const float* k_norm_b, float* k_scratch,
                                          uint32_t rows, uint32_t hidden_dim);
extern "C" int mimo26f_concat_k_nope_rot(cudaStream_t stream, const float* expanded,
                                       const float* rot, float* keys, float* values, uint32_t rows,
                                       uint32_t heads, uint32_t qk_nope, uint32_t qk_rope,
                                       uint32_t v_head);
extern "C" int mimo26f_sparse_mla(cudaStream_t stream, const float* q, const float* k,
                                const float* v, const uint32_t* allowed, const uint32_t* valid,
                                float* out, uint32_t seq_len, uint32_t key_len, uint32_t topk,
                                uint32_t n_heads, uint32_t head_dim, uint32_t v_dim);
