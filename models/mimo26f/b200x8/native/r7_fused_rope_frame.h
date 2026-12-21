#pragma once
#include <stdint.h>
// Pointer owners remain with the rank through the consumer on the bound stream.
struct mimo26f_r7_fused_frame {
    void *query, *packed, *latent, *cosine, *sine, *live, *table, *logical;
    void *rot, *cache, *indices, *length, *invalid;
    uint32_t stride, block_tokens, blocks, capacity;
};
