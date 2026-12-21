/* KV device kernels: byte-exact MLA-latent and indexer-K row access.
 *
 * The cache is a flat byte arena of `blocks_count` self-contained block payloads. All
 * address arithmetic happens on the device so the kernel reproduces the host twin's
 * layout exactly (G-W6-9 judges device against host byte for byte):
 *
 *   phys    = table[req * table_stride + pos / block_tokens]
 *   within  = pos % block_tokens
 *   mla_off = phys * block_bytes + (within * layers + layer) * per_token_mla
 *   idx_off = phys * block_bytes + mla_region_bytes
 *             + (within * full_layers + full_index) * row_bytes
 *
 * One MLA slot is the upstream `fp8_ds_mla` packed row, copied segment by segment at
 * offsets 0 / pass_bytes / pass_bytes + scale_bytes:
 *
 *   [ k_pass: NoPE e4m3 ][ k_scale: 4 x f32 ][ k_rot: RoPE bf16 ]
 *      pass_bytes           scale_bytes         rot_bytes
 *
 * FP8: 512 + 16 + 128 = 656 B; BF16: 1024 + 0 + 128 = 1152 B. The kernel stays a pure
 * byte copy -- quantization and dequantization belong to the KV producer/consumer in the
 * engine's decode step, not to the arena.
 *
 * Out-of-range requests or positions are dropped (the Rust entry validates first); the
 * kernels never write outside the arena.
 */
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

/* Address arithmetic is written out in each kernel rather than shared through a helper:
   a __device__ helper that only builds the offset hid a real bug once (it silently
   dropped the region base), and four copies that a reviewer can diff beat one
   abstraction here. */



/* Copy k_pass, k_scale then k_rot into one token's packed MLA slot. One thread per byte. */
__global__ void mimo26f_kv_write_mla_kernel(unsigned char* __restrict__ blocks,
                                          const unsigned* __restrict__ table,
                                          unsigned table_stride, unsigned blocks_count,
                                          uint64_t block_bytes, uint64_t mla_region_bytes,
                                          unsigned per_token_mla, unsigned pass_bytes,
                                          unsigned scale_bytes, unsigned layers,
                                          unsigned block_tokens, unsigned req, unsigned layer,
                                          unsigned pos, const unsigned char* __restrict__ k_pass,
                                          const unsigned char* __restrict__ k_scale,
                                          const unsigned char* __restrict__ k_rot,
                                          unsigned rot_bytes) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    /* The three segments are consecutive, so `t` is directly the offset inside the row. */
    const unsigned scale_at = pass_bytes;
    const unsigned rot_at = pass_bytes + scale_bytes;
    const unsigned total = rot_at + rot_bytes;
    if (t >= total) {
        return;
    }
    if (table == nullptr || req >= table_stride) {
        return;
    }
    const unsigned phys = table[(size_t)req * table_stride + pos / block_tokens];
    if (phys >= blocks_count) {
        return;
    }
    const unsigned within = pos % block_tokens;
    /* The MLA region starts at the block base; `mla_region_bytes` is its *size*, and the
       indexer region begins after it. Adding it here (as the first lane run did) walks the
       cache out of bounds and raises cudaError 700. */
    const uint64_t slot = (uint64_t)phys * block_bytes +
                          ((uint64_t)within * layers + layer) * per_token_mla;
    if (t < scale_at) {
        blocks[slot + t] = k_pass[t];
    } else if (t < rot_at) {
        blocks[slot + t] = k_scale[t - scale_at];
    } else {
        blocks[slot + t] = k_rot[t - rot_at];
    }
}

/* The reverse: gather one token's packed MLA slot back into contiguous pass/scale/rot. */
__global__ void mimo26f_kv_read_mla_kernel(const unsigned char* __restrict__ blocks,
                                         const unsigned* __restrict__ table,
                                         unsigned table_stride, unsigned blocks_count,
                                         uint64_t block_bytes, uint64_t mla_region_bytes,
                                         unsigned per_token_mla, unsigned pass_bytes,
                                         unsigned scale_bytes, unsigned layers,
                                         unsigned block_tokens, unsigned req, unsigned layer,
                                         unsigned pos, unsigned char* __restrict__ k_pass,
                                         unsigned char* __restrict__ k_scale,
                                         unsigned char* __restrict__ k_rot, unsigned rot_bytes) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned scale_at = pass_bytes;
    const unsigned rot_at = pass_bytes + scale_bytes;
    const unsigned total = rot_at + rot_bytes;
    if (t >= total) {
        return;
    }
    if (table == nullptr || req >= table_stride) {
        return;
    }
    const unsigned phys = table[(size_t)req * table_stride + pos / block_tokens];
    if (phys >= blocks_count) {
        return;
    }
    const unsigned within = pos % block_tokens;
    /* The MLA region starts at the block base; `mla_region_bytes` is its *size*, and the
       indexer region begins after it. Adding it here (as the first lane run did) walks the
       cache out of bounds and raises cudaError 700. */
    const uint64_t slot = (uint64_t)phys * block_bytes +
                          ((uint64_t)within * layers + layer) * per_token_mla;
    if (t < scale_at) {
        k_pass[t] = blocks[slot + t];
    } else if (t < rot_at) {
        k_scale[t - scale_at] = blocks[slot + t];
    } else {
        k_rot[t - rot_at] = blocks[slot + t];
    }
}

/* Write one indexer K row for a full layer (row_bytes = 132 in FP8, 260 in BF16). */
__global__ void mimo26f_kv_write_indexer_kernel(unsigned char* __restrict__ blocks,
                                              const unsigned* __restrict__ table,
                                              unsigned table_stride, unsigned blocks_count,
                                              uint64_t block_bytes, uint64_t mla_region_bytes,
                                              unsigned row_bytes, unsigned full_layers,
                                              unsigned block_tokens, unsigned req,
                                              unsigned full_index, unsigned pos,
                                              const unsigned char* __restrict__ row) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= row_bytes) {
        return;
    }
    if (table == nullptr || req >= table_stride) {
        return;
    }
    const unsigned phys = table[(size_t)req * table_stride + pos / block_tokens];
    if (phys >= blocks_count) {
        return;
    }
    const unsigned within = pos % block_tokens;
    const uint64_t slot = (uint64_t)phys * block_bytes + mla_region_bytes +
                          ((uint64_t)within * full_layers + full_index) * row_bytes;
    blocks[slot + t] = row[t];
}

/* Read one indexer K row back. */
__global__ void mimo26f_kv_read_indexer_kernel(const unsigned char* __restrict__ blocks,
                                             const unsigned* __restrict__ table,
                                             unsigned table_stride, unsigned blocks_count,
                                             uint64_t block_bytes, uint64_t mla_region_bytes,
                                             unsigned row_bytes, unsigned full_layers,
                                             unsigned block_tokens, unsigned req,
                                             unsigned full_index, unsigned pos,
                                             unsigned char* __restrict__ row) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= row_bytes) {
        return;
    }
    if (table == nullptr || req >= table_stride) {
        return;
    }
    const unsigned phys = table[(size_t)req * table_stride + pos / block_tokens];
    if (phys >= blocks_count) {
        return;
    }
    const unsigned within = pos % block_tokens;
    const uint64_t slot = (uint64_t)phys * block_bytes + mla_region_bytes +
                          ((uint64_t)within * full_layers + full_index) * row_bytes;
    row[t] = blocks[slot + t];
}

extern "C" int mimo26f_kv_write_mla(cudaStream_t stream, unsigned char* blocks,
                                  const unsigned* table, unsigned table_stride,
                                  unsigned blocks_count, unsigned long long block_bytes,
                                  unsigned long long mla_region_bytes, unsigned per_token_mla,
                                  unsigned pass_bytes, unsigned scale_bytes, unsigned rot_bytes,
                                  unsigned layers, unsigned block_tokens, unsigned req,
                                  unsigned layer, unsigned pos, const unsigned char* k_pass,
                                  const unsigned char* k_scale, const unsigned char* k_rot) {
    if (blocks == nullptr || k_pass == nullptr || k_rot == nullptr || pass_bytes == 0u ||
        rot_bytes == 0u || layers == 0u || block_tokens == 0u) {
        return 0;
    }
    /* An FP8 row without its scale segment is the legacy 576 B layout; refusing it here
       keeps the device entry from writing a row the consumer cannot dequantize. */
    if (scale_bytes == 0u && pass_bytes == 512u) {
        return 0;
    }
    if (scale_bytes != 0u && k_scale == nullptr) {
        return 0;
    }
    const unsigned total = pass_bytes + scale_bytes + rot_bytes;
    const unsigned threads = 128;
    const unsigned grid = (total + threads - 1) / threads;
    mimo26f_kv_write_mla_kernel<<<grid, threads, 0, stream>>>(
        blocks, table, table_stride, blocks_count, block_bytes, mla_region_bytes, per_token_mla,
        pass_bytes, scale_bytes, layers, block_tokens, req, layer, pos, k_pass, k_scale, k_rot,
        rot_bytes);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_kv_read_mla(cudaStream_t stream, const unsigned char* blocks,
                                 const unsigned* table, unsigned table_stride,
                                 unsigned blocks_count, unsigned long long block_bytes,
                                 unsigned long long mla_region_bytes, unsigned per_token_mla,
                                 unsigned pass_bytes, unsigned scale_bytes, unsigned rot_bytes,
                                 unsigned layers, unsigned block_tokens, unsigned req,
                                 unsigned layer, unsigned pos, unsigned char* k_pass,
                                 unsigned char* k_scale, unsigned char* k_rot) {
    if (blocks == nullptr || k_pass == nullptr || k_rot == nullptr || pass_bytes == 0u ||
        rot_bytes == 0u || layers == 0u || block_tokens == 0u) {
        return 0;
    }
    if (scale_bytes == 0u && pass_bytes == 512u) {
        return 0;
    }
    if (scale_bytes != 0u && k_scale == nullptr) {
        return 0;
    }
    const unsigned total = pass_bytes + scale_bytes + rot_bytes;
    const unsigned threads = 128;
    const unsigned grid = (total + threads - 1) / threads;
    mimo26f_kv_read_mla_kernel<<<grid, threads, 0, stream>>>(
        blocks, table, table_stride, blocks_count, block_bytes, mla_region_bytes, per_token_mla,
        pass_bytes, scale_bytes, layers, block_tokens, req, layer, pos, k_pass, k_scale, k_rot,
        rot_bytes);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_kv_write_indexer(cudaStream_t stream, unsigned char* blocks,
                                      const unsigned* table, unsigned table_stride,
                                      unsigned blocks_count, unsigned long long block_bytes,
                                      unsigned long long mla_region_bytes, unsigned row_bytes,
                                      unsigned full_layers, unsigned block_tokens, unsigned req,
                                      unsigned full_index, unsigned pos,
                                      const unsigned char* row) {
    if (blocks == nullptr || row == nullptr || row_bytes == 0u || full_layers == 0u ||
        block_tokens == 0u || full_index >= full_layers) {
        return 0;
    }
    const unsigned threads = 128;
    const unsigned grid = (row_bytes + threads - 1) / threads;
    mimo26f_kv_write_indexer_kernel<<<grid, threads, 0, stream>>>(
        blocks, table, table_stride, blocks_count, block_bytes, mla_region_bytes, row_bytes,
        full_layers, block_tokens, req, full_index, pos, row);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_kv_read_indexer(cudaStream_t stream, const unsigned char* blocks,
                                     const unsigned* table, unsigned table_stride,
                                     unsigned blocks_count, unsigned long long block_bytes,
                                     unsigned long long mla_region_bytes, unsigned row_bytes,
                                     unsigned full_layers, unsigned block_tokens, unsigned req,
                                     unsigned full_index, unsigned pos, unsigned char* row) {
    if (blocks == nullptr || row == nullptr || row_bytes == 0u || full_layers == 0u ||
        block_tokens == 0u || full_index >= full_layers) {
        return 0;
    }
    const unsigned threads = 128;
    const unsigned grid = (row_bytes + threads - 1) / threads;
    mimo26f_kv_read_indexer_kernel<<<grid, threads, 0, stream>>>(
        blocks, table, table_stride, blocks_count, block_bytes, mla_region_bytes, row_bytes,
        full_layers, block_tokens, req, full_index, pos, row);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

/* ---------------------------------------------------------------------------
 * E4: the same three actions, but with `request` and `position` read from the
 * 16-byte decode parameter slot (`params[0]`, `params[1]`; `params[2]` is
 * `valid_len`, consumed by the top-k kernel) instead of being launch arguments.
 *
 * A captured graph bakes its launch arguments, so a variant whose address depends
 * on `req`/`pos` could only ever replay into the slot it was captured for. Reading
 * the two values on device is what lets one graph serve every position of a
 * bucket; the body of each kernel is otherwise identical to the argument form
 * (kept as a separate copy on purpose; see the file comment).
 * ------------------------------------------------------------------------- */

__global__ void mimo26f_kv_write_mla_params_kernel(unsigned char* __restrict__ blocks,
                                                 const unsigned* __restrict__ table,
                                                 unsigned table_stride, unsigned blocks_count,
                                                 uint64_t block_bytes, uint64_t mla_region_bytes,
                                                 unsigned per_token_mla, unsigned pass_bytes,
                                                 unsigned scale_bytes, unsigned layers,
                                                 unsigned block_tokens,
                                                 const unsigned* __restrict__ params,
                                                 unsigned layer,
                                                 const unsigned char* __restrict__ k_pass,
                                                 const unsigned char* __restrict__ k_scale,
                                                 const unsigned char* __restrict__ k_rot,
                                                 unsigned rot_bytes) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned scale_at = pass_bytes;
    const unsigned rot_at = pass_bytes + scale_bytes;
    const unsigned total = rot_at + rot_bytes;
    if (t >= total || table == nullptr || params == nullptr) {
        return;
    }
    const unsigned req = params[0];
    const unsigned pos = params[1];
    if (req >= table_stride) {
        return;
    }
    const unsigned phys = table[(size_t)req * table_stride + pos / block_tokens];
    if (phys >= blocks_count) {
        return;
    }
    const unsigned within = pos % block_tokens;
    const uint64_t slot = (uint64_t)phys * block_bytes +
                          ((uint64_t)within * layers + layer) * per_token_mla;
    if (t < scale_at) {
        blocks[slot + t] = k_pass[t];
    } else if (t < rot_at) {
        blocks[slot + t] = k_scale[t - scale_at];
    } else {
        blocks[slot + t] = k_rot[t - rot_at];
    }
}

__global__ void mimo26f_kv_read_mla_params_kernel(const unsigned char* __restrict__ blocks,
                                                const unsigned* __restrict__ table,
                                                unsigned table_stride, unsigned blocks_count,
                                                uint64_t block_bytes, uint64_t mla_region_bytes,
                                                unsigned per_token_mla, unsigned pass_bytes,
                                                unsigned scale_bytes, unsigned layers,
                                                unsigned block_tokens,
                                                const unsigned* __restrict__ params,
                                                unsigned layer,
                                                unsigned char* __restrict__ k_pass,
                                                unsigned char* __restrict__ k_scale,
                                                unsigned char* __restrict__ k_rot,
                                                unsigned rot_bytes) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned scale_at = pass_bytes;
    const unsigned rot_at = pass_bytes + scale_bytes;
    const unsigned total = rot_at + rot_bytes;
    if (t >= total || table == nullptr || params == nullptr) {
        return;
    }
    const unsigned req = params[0];
    const unsigned pos = params[1];
    if (req >= table_stride) {
        return;
    }
    const unsigned phys = table[(size_t)req * table_stride + pos / block_tokens];
    if (phys >= blocks_count) {
        return;
    }
    const unsigned within = pos % block_tokens;
    const uint64_t slot = (uint64_t)phys * block_bytes +
                          ((uint64_t)within * layers + layer) * per_token_mla;
    if (t < scale_at) {
        k_pass[t] = blocks[slot + t];
    } else if (t < rot_at) {
        k_scale[t - scale_at] = blocks[slot + t];
    } else {
        k_rot[t - rot_at] = blocks[slot + t];
    }
}

__global__ void mimo26f_kv_write_indexer_params_kernel(unsigned char* __restrict__ blocks,
                                                     const unsigned* __restrict__ table,
                                                     unsigned table_stride,
                                                     unsigned blocks_count, uint64_t block_bytes,
                                                     uint64_t mla_region_bytes, unsigned row_bytes,
                                                     unsigned full_layers,
                                                     unsigned block_tokens,
                                                     const unsigned* __restrict__ params,
                                                     unsigned full_index,
                                                     const unsigned char* __restrict__ row) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= row_bytes || table == nullptr || params == nullptr) {
        return;
    }
    const unsigned req = params[0];
    const unsigned pos = params[1];
    if (req >= table_stride) {
        return;
    }
    const unsigned phys = table[(size_t)req * table_stride + pos / block_tokens];
    if (phys >= blocks_count) {
        return;
    }
    const unsigned within = pos % block_tokens;
    const uint64_t slot = (uint64_t)phys * block_bytes + mla_region_bytes +
                          ((uint64_t)within * full_layers + full_index) * row_bytes;
    blocks[slot + t] = row[t];
}

extern "C" int mimo26f_kv_write_mla_params(cudaStream_t stream, unsigned char* blocks,
                                         const unsigned* table, unsigned table_stride,
                                         unsigned blocks_count, unsigned long long block_bytes,
                                         unsigned long long mla_region_bytes,
                                         unsigned per_token_mla, unsigned pass_bytes,
                                         unsigned scale_bytes, unsigned rot_bytes, unsigned layers,
                                         unsigned block_tokens, const unsigned* params,
                                         unsigned layer, const unsigned char* k_pass,
                                         const unsigned char* k_scale,
                                         const unsigned char* k_rot) {
    if (blocks == nullptr || params == nullptr || k_pass == nullptr || k_rot == nullptr ||
        pass_bytes == 0u || rot_bytes == 0u || layers == 0u || block_tokens == 0u) {
        return 0;
    }
    if (scale_bytes == 0u && pass_bytes == 512u) {
        return 0;
    }
    if (scale_bytes != 0u && k_scale == nullptr) {
        return 0;
    }
    const unsigned total = pass_bytes + scale_bytes + rot_bytes;
    const unsigned threads = 128;
    const unsigned grid = (total + threads - 1) / threads;
    mimo26f_kv_write_mla_params_kernel<<<grid, threads, 0, stream>>>(
        blocks, table, table_stride, blocks_count, block_bytes, mla_region_bytes, per_token_mla,
        pass_bytes, scale_bytes, layers, block_tokens, params, layer, k_pass, k_scale, k_rot,
        rot_bytes);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_kv_read_mla_params(cudaStream_t stream, const unsigned char* blocks,
                                        const unsigned* table, unsigned table_stride,
                                        unsigned blocks_count, unsigned long long block_bytes,
                                        unsigned long long mla_region_bytes,
                                        unsigned per_token_mla, unsigned pass_bytes,
                                        unsigned scale_bytes, unsigned rot_bytes, unsigned layers,
                                        unsigned block_tokens, const unsigned* params,
                                        unsigned layer, unsigned char* k_pass,
                                        unsigned char* k_scale, unsigned char* k_rot) {
    if (blocks == nullptr || params == nullptr || k_pass == nullptr || k_rot == nullptr ||
        pass_bytes == 0u || rot_bytes == 0u || layers == 0u || block_tokens == 0u) {
        return 0;
    }
    if (scale_bytes == 0u && pass_bytes == 512u) {
        return 0;
    }
    if (scale_bytes != 0u && k_scale == nullptr) {
        return 0;
    }
    const unsigned total = pass_bytes + scale_bytes + rot_bytes;
    const unsigned threads = 128;
    const unsigned grid = (total + threads - 1) / threads;
    mimo26f_kv_read_mla_params_kernel<<<grid, threads, 0, stream>>>(
        blocks, table, table_stride, blocks_count, block_bytes, mla_region_bytes, per_token_mla,
        pass_bytes, scale_bytes, layers, block_tokens, params, layer, k_pass, k_scale, k_rot,
        rot_bytes);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}

extern "C" int mimo26f_kv_write_indexer_params(cudaStream_t stream, unsigned char* blocks,
                                             const unsigned* table, unsigned table_stride,
                                             unsigned blocks_count,
                                             unsigned long long block_bytes,
                                             unsigned long long mla_region_bytes,
                                             unsigned row_bytes, unsigned full_layers,
                                             unsigned block_tokens, const unsigned* params,
                                             unsigned full_index, const unsigned char* row) {
    if (blocks == nullptr || params == nullptr || row == nullptr || row_bytes == 0u ||
        full_layers == 0u || block_tokens == 0u || full_index >= full_layers) {
        return 0;
    }
    const unsigned threads = 128;
    const unsigned grid = (row_bytes + threads - 1) / threads;
    mimo26f_kv_write_indexer_params_kernel<<<grid, threads, 0, stream>>>(
        blocks, table, table_stride, blocks_count, block_bytes, mla_region_bytes, row_bytes,
        full_layers, block_tokens, params, full_index, row);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
namespace {
__global__ void mimo26f_kv_indexer_history_bf16_kernel(
    const unsigned char* __restrict__ blocks, const unsigned* __restrict__ table,
    unsigned blocks_count, uint64_t block_bytes, uint64_t mla_region_bytes,
    unsigned full_layers, unsigned full_index, const unsigned* __restrict__ params,
    const float* __restrict__ current, float* __restrict__ output, unsigned* invalid) {
    const unsigned row = blockIdx.x;
    const unsigned column = threadIdx.x;
    const unsigned position = params[1];
    float value = 0.0f;
    unsigned problem = 0;
    if (params[0] != 0 || position >= 128 || params[2] != position + 1) {
        problem = 1;
    } else if (row == position) {
        value = current[column];
    } else if (row < position) {
        const unsigned block = table[0];
        if (block >= blocks_count) {
            problem = 2;
        } else {
            const uint64_t offset = uint64_t(block) * block_bytes + mla_region_bytes
                + (uint64_t(row) * full_layers + full_index) * 260;
            const auto* payload = blocks + offset;
            if (*reinterpret_cast<const unsigned*>(payload + 256) != 0x3f800000u) {
                problem = 4;
            } else {
                value = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(payload)[column]);
            }
        }
    }
    output[size_t(row) * 128 + column] = value;
    if (column == 0 && problem) atomicOr(invalid, problem);
}
}  // namespace

extern "C" int mimo26f_kv_indexer_history_bf16(
    cudaStream_t stream, const unsigned char* blocks, const unsigned* table, unsigned blocks_count,
    unsigned long long block_bytes, unsigned long long mla_region_bytes,
    unsigned full_layers, unsigned full_index, const unsigned* params, const float* current,
    float* output, unsigned* invalid) {
    if (!stream || !blocks || !table || !blocks_count || !full_layers || full_index >= full_layers
        || !params || !current || !output || !invalid) return 0;
    mimo26f_kv_indexer_history_bf16_kernel<<<128, 128, 0, stream>>>(
        blocks, table, blocks_count, block_bytes, mla_region_bytes,
        full_layers, full_index, params, current, output, invalid);
    return cudaPeekAtLastError() == cudaSuccess ? 1 : 0;
}
