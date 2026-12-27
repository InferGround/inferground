//! The 649 `vit.*` tensors in device layout ([`crate::layout`]), produced one block at a time so
//! that the host holds at most one block next to the device copy.

use anyhow::Result;

use crate::layout::{pack_qkv_bias, pack_qkv_weight, pad_o_proj, reorder_merger_conv, to_f32};
use crate::safetensors::VitIndex;

/// One block in device layout.
pub struct HostBlock {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    /// [6144, 1536]: q | k | v, each 16 heads padded to 128.
    pub wqkv: Vec<u16>,
    /// [6144]
    pub bqkv: Vec<u16>,
    /// [1536, 2048]
    pub wo: Vec<u16>,
    pub bo: Vec<u16>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    /// [6144, 1536]
    pub w1: Vec<u16>,
    pub b1: Vec<u16>,
    /// [1536, 6144]
    pub w2: Vec<u16>,
    pub b2: Vec<u16>,
}

impl HostBlock {
    pub fn load(index: &VitIndex, layer: usize) -> Result<Self> {
        let p = format!("vit.layers.{layer}.");
        let t = |s: &str| index.read_bf16(&format!("{p}{s}"));
        Ok(Self {
            ln1_w: to_f32(&t("input_layernorm.weight")?),
            ln1_b: to_f32(&t("input_layernorm.bias")?),
            wqkv: pack_qkv_weight(&t("self_attn.q_proj.weight")?, &t("self_attn.k_proj.weight")?, &t("self_attn.v_proj.weight")?),
            bqkv: pack_qkv_bias(&t("self_attn.q_proj.bias")?, &t("self_attn.k_proj.bias")?, &t("self_attn.v_proj.bias")?),
            wo: pad_o_proj(&t("self_attn.o_proj.weight")?),
            bo: t("self_attn.o_proj.bias")?,
            ln2_w: to_f32(&t("post_attention_layernorm.weight")?),
            ln2_b: to_f32(&t("post_attention_layernorm.bias")?),
            w1: t("mlp.dense_h_to_4h.weight")?,
            b1: t("mlp.dense_h_to_4h.bias")?,
            w2: t("mlp.dense_4h_to_h.weight")?,
            b2: t("mlp.dense_4h_to_h.bias")?,
        })
    }

    /// Bytes of this block in device layout.
    pub fn device_bytes(&self) -> usize {
        4 * (self.ln1_w.len() + self.ln1_b.len() + self.ln2_w.len() + self.ln2_b.len())
            + 2 * (self.wqkv.len()
                + self.bqkv.len()
                + self.wo.len()
                + self.bo.len()
                + self.w1.len()
                + self.b1.len()
                + self.w2.len()
                + self.b2.len())
    }
}

/// The embedding and merger tensors in device layout (the position table stays on the host).
pub struct HostOuter {
    /// [1536, 768] (the patch convolution as stored, K index `c * 256 + y * 16 + x`).
    pub patch_w: Vec<u16>,
    pub patch_b: Vec<u16>,
    /// [16385, 1536] BF16; interpolated on the host ([`crate::posemb::PosTable`]).
    pub pos_table: Vec<u16>,
    /// RMSNorm weight [1536] (BF16, FlashInfer's rmsnorm takes the input dtype).
    pub norm_w: Vec<u16>,
    /// [6144, 6144], K index `(ky * 2 + kx) * 1536 + c`.
    pub c1_w: Vec<u16>,
    pub c1_b: Vec<u16>,
    /// [6144, 6144]
    pub c2_w: Vec<u16>,
    pub c2_b: Vec<u16>,
    /// [6144]
    pub newline: Vec<u16>,
}

impl HostOuter {
    pub fn load(index: &VitIndex) -> Result<Self> {
        Ok(Self {
            patch_w: index.read_bf16("vit.embeddings.patch_embedding.weight")?,
            patch_b: index.read_bf16("vit.embeddings.patch_embedding.bias")?,
            pos_table: index.read_bf16("vit.embeddings.position_embedding.weight")?,
            norm_w: index.read_bf16("vit.perceive.norm.weight")?,
            c1_w: reorder_merger_conv(&index.read_bf16("vit.perceive.proj.0.weight")?),
            c1_b: index.read_bf16("vit.perceive.proj.0.bias")?,
            c2_w: index.read_bf16("vit.perceive.proj.2.weight")?,
            c2_b: index.read_bf16("vit.perceive.proj.2.bias")?,
            newline: index.read_bf16("vit.perceive.image_newline")?,
        })
    }

    /// Bytes on the device (everything but the position table).
    pub fn device_bytes(&self) -> usize {
        2 * (self.patch_w.len()
            + self.patch_b.len()
            + self.norm_w.len()
            + self.c1_w.len()
            + self.c1_b.len()
            + self.c2_w.len()
            + self.c2_b.len()
            + self.newline.len())
    }
}

/// Device bytes of all weights (27 blocks and the outer tensors), computed from the layout
/// rules without reading the checkpoint.
pub fn device_weight_bytes() -> usize {
    use crate::config::*;
    let block = 4 * 4 * HIDDEN
        + 2 * (QKV_PAD * HIDDEN + QKV_PAD + HIDDEN * ATTN_PAD + HIDDEN + 2 * MLP * HIDDEN + MLP + HIDDEN);
    let outer = 2 * (HIDDEN * PATCH_ELEMS
        + HIDDEN
        + HIDDEN
        + MERGER_HIDDEN * MERGER_HIDDEN
        + MERGER_HIDDEN
        + OUT_HIDDEN * MERGER_HIDDEN
        + OUT_HIDDEN
        + OUT_HIDDEN);
    LAYERS * block + outer
}
