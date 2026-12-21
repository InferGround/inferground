// Pure original rank-local KV shape gate; actual CUDA ownership is checked separately.
#pragma once
#include "abi.hpp"
namespace mimo26f_layer_graph {
inline bool actual_rank_kv_geometry(const KvView&kv,int owner) {
 return owner>=0&&owner<8&&kv.request==unsigned(owner)&&kv.blocks_count==unsigned(owner)+1&&kv.table_stride==8&&kv.block_tokens==128
  &&kv.layers==78&&kv.full_layers==21&&kv.pass_bytes==1024&&kv.scale_bytes==0&&kv.rot_bytes==128&&kv.row_bytes==260
  &&kv.mla_region_bytes==1152ULL*128*78&&kv.block_bytes==12200448
  &&kv.blocks.bytes==size_t(kv.blocks_count)*kv.block_bytes&&kv.table.bytes==8*8*4&&kv.params.bytes==16;
}
}
