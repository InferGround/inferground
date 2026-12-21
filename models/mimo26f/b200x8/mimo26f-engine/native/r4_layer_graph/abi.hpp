// Model-private fixed-input layer graph ABI. Actual storage is retained by Rust.
#pragma once
#include "layout.hpp"
namespace mimo26f_layer_graph {
struct Matrix {Span weight;Span scale;};
enum class MatrixId:uint32_t {SharedGate,SharedUp,SharedDown,Qa,Kva,Qb,Kvb,Output,Count};
struct KvView {
 Span blocks,table,params;
 uint64_t block_bytes,mla_region_bytes;
 uint32_t blocks_count,table_stride,block_tokens,request,layers,full_layers,pass_bytes,scale_bytes,rot_bytes,row_bytes;
};
struct LayerDescriptor {
 uint32_t layer;
 int32_t full_index;
 Span history_keys,history_values;
 Span input_norm,qa_norm,kv_norm,post_norm;
 Span index_wk,index_norm,index_bias;
 Matrix matrices[8];
};
struct CreateDescriptor {
 uint32_t abi;
 int32_t owner;
 uint32_t observed,prefix_rows;
 void*stream;
 void*borrowed_reader_event;
 Span scratch,hidden,cos_heads,sin_heads,indices,valid;
 KvView kv;
 const char*original_dense_image;
 float rms_epsilon;
 uint32_t reserved;
};
static_assert(sizeof(Span)==16&&alignof(Span)==8,"Explicit shared span ABI");
static_assert(sizeof(Matrix)==32&&alignof(Matrix)==8,"Explicit shared matrix ABI");
static_assert(sizeof(KvView)==104&&alignof(KvView)==8,"Explicit shared KV ABI");
static_assert(sizeof(LayerDescriptor)==408&&alignof(LayerDescriptor)==8,"Explicit shared layer ABI");
static_assert(sizeof(CreateDescriptor)==248&&alignof(CreateDescriptor)==8,"Explicit shared creation ABI");
}
