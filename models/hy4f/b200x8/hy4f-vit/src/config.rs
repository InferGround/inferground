//! The vision tower's fixed geometry and the checkpoint values it is checked against.
//!
//! Reference: vLLM 5790aa81 `vllm/models/hy_v4/nvidia/vision.py` (paths relative to the vLLM
//! repository) and the checkpoint's `config.json` `vision_config` (Hy4f-FP8, revision d063b585).

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

/// Width of the tower (`hidden_size`).
pub const HIDDEN: usize = 1152;
/// Attention heads (`num_attention_heads` = `num_key_value_heads`).
pub const HEADS: usize = 16;
/// Head dimension, 1152 / 16 (vision.py:38).
pub const HEAD_DIM: usize = 72;
/// The head dimension of the attention kernel; q, k and v are zero-padded to it at load time.
pub const HEAD_DIM_PAD: usize = 128;
/// Packed QKV row: (16 + 16 + 16) heads of 128.
pub const QKV_PAD: usize = 3 * HEADS * HEAD_DIM_PAD;
/// Attention output row: 16 heads of 128.
pub const ATTN_PAD: usize = HEADS * HEAD_DIM_PAD;
/// Blocks (`num_hidden_layers`).
pub const LAYERS: usize = 27;
/// MLP width (`intermediate_size`).
pub const MLP: usize = 4304;
/// Patch side and input channels.
pub const PATCH: usize = 16;
pub const CHANNELS: usize = 3;
/// One patch: 3 x 16 x 16, channel first (`c * 256 + y * 16 + x`).
pub const PATCH_ELEMS: usize = CHANNELS * PATCH * PATCH;
/// Side of the learned position grid: `max_image_size / patch_size` = 2048 / 16 (vision.py:135).
pub const POS_EDGE: usize = 128;
/// Spatial merge of the merger (2 x 2 patches per token).
pub const MERGE: usize = 2;
/// Merger hidden width: 1152 * 2^2 = 4608 (`perceive_intermediate_size` unset, vision.py:201).
pub const MERGER_HIDDEN: usize = HIDDEN * MERGE * MERGE;
/// Output width (`out_hidden_size`).
pub const OUT_HIDDEN: usize = 3072;
/// `rms_norm_eps`, used by every LayerNorm and the merger RMSNorm (vision.py:117-120, 204).
pub const EPS: f64 = 1e-5;
/// Most patches of one image: 2048^2 / 16^2 (max_pixels 4194304).
pub const MAX_PATCHES: usize = 16384;
/// Most merged rows of one image: `smart_resize` keeps H <= sqrt(200 * 4194304) and H a
/// multiple of 32, so H / 32 <= 905.
pub const MAX_MERGED_ROWS: usize = 905;

/// The softmax scale: 72^-0.5, the unpadded head dimension (vision.py:56-58).
pub fn softmax_scale() -> f64 {
    (HEAD_DIM as f64).powf(-0.5)
}

/// Checks `config.json` `vision_config` against the geometry above; a different checkpoint is
/// refused with the key and both values.
pub fn check_checkpoint(dir: &Path) -> Result<()> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).with_context(|| format!("cannot read {}", path.display()))?;
    let top: Value = serde_json::from_str(&text).context("config.json is not valid JSON")?;
    let vc = top.get("vision_config").context("config.json has no vision_config")?;
    let want_int: [(&str, usize); 11] = [
        ("hidden_size", HIDDEN),
        ("num_attention_heads", HEADS),
        ("num_key_value_heads", HEADS),
        ("num_hidden_layers", LAYERS),
        ("intermediate_size", MLP),
        ("patch_size", PATCH),
        ("num_channels", CHANNELS),
        ("max_image_size", POS_EDGE * PATCH),
        ("spatial_merge_size", MERGE),
        ("out_hidden_size", OUT_HIDDEN),
        ("temporal_patch_size", 1),
    ];
    for (key, want) in want_int {
        let got = vc.get(key).and_then(Value::as_u64);
        ensure!(got == Some(want as u64), "config.json vision_config.{key} is {got:?}, this build needs {want}");
    }
    let eps = vc.get("rms_norm_eps").and_then(Value::as_f64);
    ensure!(eps == Some(EPS), "config.json vision_config.rms_norm_eps is {eps:?}, this build needs {EPS}");
    let strings: [(&str, &str); 3] =
        [("hidden_act", "gelu"), ("interpolate_mode", "bilinear"), ("projector_type", "rmsnorm_mlp_adapter")];
    for (key, want) in strings {
        let got = vc.get(key).and_then(Value::as_str);
        ensure!(got == Some(want), "config.json vision_config.{key} is {got:?}, this build needs {want:?}");
    }
    if vc.get("use_2d_rope").and_then(Value::as_bool).unwrap_or(false) {
        bail!("config.json vision_config.use_2d_rope is true; this build implements no 2D rope");
    }
    if !vc.get("use_image_newline_token").and_then(Value::as_bool).unwrap_or(true) {
        bail!("config.json vision_config.use_image_newline_token is false; this build appends the newline column");
    }
    if vc.get("perceive_intermediate_size").is_some_and(|v| !v.is_null()) {
        bail!("config.json vision_config.perceive_intermediate_size is set; this build needs it unset");
    }
    let extra = vc.get("cat_extra_token").and_then(Value::as_u64).unwrap_or(0);
    ensure!(extra == 0, "config.json vision_config.cat_extra_token is {extra}, this build needs 0");
    Ok(())
}

/// Merged token grid of a `gh` x `gw` patch grid: `(gh / 2, gw / 2 + 1)` with the newline
/// column (vLLM `processors/hy_v4.py:386-406`).
pub fn token_grid(gh: usize, gw: usize) -> (usize, usize) {
    (gh / MERGE, gw / MERGE + 1)
}
