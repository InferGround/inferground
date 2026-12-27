// Shared model-private native descriptor ABI; actual parent storage stays in the engine.
use std::ffi::{c_char,c_void};
#[repr(C)]
#[derive(Clone,Copy)]
pub(crate) struct Span {pub pointer:*mut c_void,pub bytes:usize}
#[repr(C)]
#[derive(Clone,Copy)]
pub(crate) struct Matrix {pub weight:Span,pub scale:Span}
#[repr(C)]
#[derive(Clone,Copy)]
pub(crate) struct KvView {
 pub blocks:Span,pub table:Span,pub params:Span,
 pub block_bytes:u64,pub mla_region_bytes:u64,
 pub blocks_count:u32,pub table_stride:u32,pub block_tokens:u32,pub request:u32,
 pub layers:u32,pub full_layers:u32,pub pass_bytes:u32,pub scale_bytes:u32,pub rot_bytes:u32,pub row_bytes:u32,
}
#[repr(C)]
#[derive(Clone,Copy)]
pub(crate) struct LayerDescriptor {
 pub layer:u32,pub full_index:i32,
 pub history_keys:Span,pub history_values:Span,
 pub input_norm:Span,pub qa_norm:Span,pub kv_norm:Span,pub post_norm:Span,
 pub index_wk:Span,pub index_norm:Span,pub index_bias:Span,
 pub matrices:[Matrix;8],
}
#[repr(C)]
#[derive(Clone,Copy)]
pub(crate) struct CreateDescriptor {
 pub abi:u32,pub owner:i32,pub observed:u32,pub prefix_rows:u32,
 pub stream:*mut c_void,pub borrowed_reader_event:*mut c_void,
 pub scratch:Span,pub hidden:Span,pub cos_heads:Span,pub sin_heads:Span,pub indices:Span,pub valid:Span,
 pub kv:KvView,pub original_dense_image:*const c_char,pub rms_epsilon:f32,pub reserved:u32,
}
