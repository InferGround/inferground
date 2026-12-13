//! Encoder domain (H3 D7): the Qwen3-VL text tower (slice P4.2-c4), the vision
//! block (slice P4.2-c5a) and the vision-tower surround (slice P4.2-c5b).
//!
//! The tower surround reuses this module's public primitives; see `tower.rs` for
//! why three of `vision.rs`'s private helpers are mirrored there.

pub mod st_weights;
pub mod text;
pub mod tower;
pub mod vision;

pub use text::{
    build_inputs, build_weights, encoder_mrope, linear, rms_norm_rows, text_forward,
    text_forward_with, ForwardOptions, TextConfig, TextInputs, WeightBag, TEXT_TOWER,
};
pub use tower::{
    build_patches, build_weights as build_tower_weights, frame_cu_seqlens, patch_merger,
    pos_embed_interpolate, run_tower, tower_cos_sin, vision_rotary, vision_tower_forward,
    TowerOptions, TowerResult, TowerWeightBag, VisionTowerConfig, VISION_TOWER,
};
pub use vision::{
    build_input as build_vision_input, build_weights as build_vision_weights, layer_norm_last_dim,
    linear_bias, vision_block, vision_rope, vision_rope_tables, BlockOptions, VisionBlockConfig,
    VisionWeightBag, VISION_BLOCK, VISION_CU_SEQLENS,
};
