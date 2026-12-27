//! Hy4f's attention sinks.
//!
//! Every attention layer has one learnable sink logit per head,
//! `model.layers.N.self_attn.learnable_sink_param`, float32 `[64]` in the checkpoint. They are
//! read as the competitor reads them (SGLang `srt/models/hunyuan_v4.py`, `_sink_weight_loader`:
//! the tensor's values as float32, not multiplied by the softmax scale, sign unchanged, as
//! the gate 1 kernel comparison checked) and handed to the packed decoder, which passes each layer's 64
//! values to the sparse MLA kernel as its attention sinks (FlashInfer's `attention_sinks`, the
//! kernel's `ptrAttentionSinks`). The service has no path without them.
//!
//! The five DFly2 draft layers (`model.dfly_layers.N.self_attn.learnable_sink_param`, BF16 `[64]`)
//! follow the trunk's 78 rows when DFly2 is on ([`load_with_dfly`]): draft layer i is sink row
//! 78 + i, its BF16 values widened to float32 exactly.
use std::collections::BTreeMap;
use std::path::Path;

use crate::weights::safetensors::{load_index, read_shard_header, read_tensor_bytes, Dtype};
use crate::{Error, Result};

/// Attention layers with a sink, in order.
pub const LAYERS: usize = crate::hy4f_contract::LAYERS as usize;
/// Sinks per layer: one per attention head (the packed decoder's 64 heads).
pub const HEADS: usize = crate::r5_native_mla::HEADS;
/// Sink rows with DFly2 on: the trunk's 78, then the five draft layers' (row 78 + i).
pub const ROWS_WITH_DFLY: usize = LAYERS + crate::forward_device::capacity_dfly_weights::DFLY_LAYERS;

/// The checkpoint name of DFly2 draft layer `layer`'s sinks.
pub fn dfly_key(layer: usize) -> String {
    format!("model.dfly_layers.{layer}.self_attn.learnable_sink_param")
}

/// The trunk's sinks ([`load`]) followed by the five DFly2 draft layers' ([`load_dfly`]):
/// `[ROWS_WITH_DFLY][HEADS]` float32, the packed decoder's sink table with DFly2 on.
pub fn load_with_dfly(checkpoint: &Path) -> Result<Vec<f32>> {
    let index = load_index(&checkpoint.join("model.safetensors.index.json"))?;
    let mut values = load_from(checkpoint, &index.weight_map)?;
    values.extend(load_dfly_from(checkpoint, &index.weight_map)?);
    Ok(values)
}

/// The five DFly2 draft layers' sinks, layer-major (`[5][HEADS]` float32): each tensor BF16 of shape
/// `[HEADS]` and finite, widened to float32 exactly (the BF16 bits in the upper half).
pub fn load_dfly(checkpoint: &Path) -> Result<Vec<f32>> {
    let index = load_index(&checkpoint.join("model.safetensors.index.json"))?;
    load_dfly_from(checkpoint, &index.weight_map)
}

fn load_dfly_from(checkpoint: &Path, weight_map: &BTreeMap<String, String>) -> Result<Vec<f32>> {
    let layers = crate::forward_device::capacity_dfly_weights::DFLY_LAYERS;
    let dfly_heads = crate::hy4f_contract::DSA_HEADS as usize;
    let mut values = Vec::with_capacity(layers * HEADS);
    for layer in 0..layers {
        let name = dfly_key(layer);
        let shard = weight_map
            .get(&name)
            .ok_or_else(|| Error::new(format!("attention sinks: the checkpoint index has no {name}")))?;
        let path = checkpoint.join(shard);
        let header = read_shard_header(&path)?;
        let info = header
            .tensors
            .get(&name)
            .ok_or_else(|| Error::new(format!("attention sinks: {shard} does not declare {name}")))?;
        if info.dtype != Dtype::BF16 || info.shape != [dfly_heads as u64] {
            return Err(Error::new(format!(
                "attention sinks: {name} is {:?} {:?}, expected BF16 [{dfly_heads}]",
                info.dtype, info.shape
            )));
        }
        let bytes = read_tensor_bytes(&path, &name)?;
        values.extend(widen_bf16_sinks_padded(&name, &bytes, dfly_heads)?);
    }
    Ok(values)
}

/// `count` little-endian BF16 sinks widened to float32 and zero-padded to `HEADS` stride.
pub fn widen_bf16_sinks_padded(name: &str, bytes: &[u8], count: usize) -> Result<Vec<f32>> {
    if bytes.len() != count * 2 || count > HEADS {
        return Err(Error::new(format!("attention sinks: {name} holds {} bytes", bytes.len())));
    }
    let mut values: Vec<f32> =
        bytes.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::new(format!("attention sinks: {name} holds a non-finite value")));
    }
    values.resize(HEADS, 0.0);
    Ok(values)
}

/// `HEADS` little-endian BF16 sinks widened to float32 exactly; a non-finite one is refused.
pub fn widen_bf16_sinks(name: &str, bytes: &[u8]) -> Result<Vec<f32>> {
    widen_bf16_sinks_padded(name, bytes, HEADS)
}

/// Refuse a path that passes no sinks (the legacy BF16 research decode, `r5_native_mla::Runtime`)
/// for a Hy4f configuration (a runtime check, not a comment). `routed_scaling` is
/// the configuration's `routed_scaling_factor` as the forward configuration carries it (Hy4f's
/// 2.827, `hy4f_contract::ROUTED_SCALING`; GLM-5.3's 2.5); `declares_sinks` is whether the
/// checkpoint declares layer 0's sinks.
pub fn refuse_sinkless_path(path: &str, routed_scaling: f32, declares_sinks: bool) -> Result<()> {
    if declares_sinks || routed_scaling.to_bits() == crate::hy4f_contract::ROUTED_SCALING.to_bits() {
        return Err(Error::new(format!(
            "{path} passes no attention sinks; a Hy4f configuration never runs it"
        )));
    }
    Ok(())
}

/// The checkpoint name of layer `layer`'s sinks.
pub fn key(layer: usize) -> String {
    format!("model.layers.{layer}.self_attn.learnable_sink_param")
}

/// The sinks of every layer, layer-major (`[LAYERS][HEADS]` float32), read from the checkpoint
/// directory `checkpoint` (its `model.safetensors.index.json` and shards). Each tensor must be
/// F32 of shape `[HEADS]` and finite; its values are returned exactly as stored.
pub fn load(checkpoint: &Path) -> Result<Vec<f32>> {
    let index = load_index(&checkpoint.join("model.safetensors.index.json"))?;
    load_from(checkpoint, &index.weight_map)
}

fn load_from(checkpoint: &Path, weight_map: &BTreeMap<String, String>) -> Result<Vec<f32>> {
    let mut values = Vec::with_capacity(LAYERS * HEADS);
    for layer in 0..LAYERS {
        let expected_heads = crate::hy4f_contract::layer_heads(layer);
        let name = key(layer);
        let shard = weight_map
            .get(&name)
            .ok_or_else(|| Error::new(format!("attention sinks: the checkpoint index has no {name}")))?;
        let path = checkpoint.join(shard);
        let header = read_shard_header(&path)?;
        let info = header
            .tensors
            .get(&name)
            .ok_or_else(|| Error::new(format!("attention sinks: {shard} does not declare {name}")))?;
        if info.dtype != Dtype::F32 || info.shape != [expected_heads as u64] {
            return Err(Error::new(format!(
                "attention sinks: {name} is {:?} {:?}, expected F32 [{expected_heads}]",
                info.dtype, info.shape
            )));
        }
        let bytes = read_tensor_bytes(&path, &name)?;
        if bytes.len() != expected_heads * 4 {
            return Err(Error::new(format!("attention sinks: {name} holds {} bytes", bytes.len())));
        }
        for chunk in bytes.chunks_exact(4) {
            let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !value.is_finite() {
                return Err(Error::new(format!("attention sinks: {name} holds a non-finite value")));
            }
            values.push(value);
        }
        for _ in expected_heads..HEADS {
            values.push(0.0);
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A one-shard checkpoint whose layer `l`, head `h` sink is `f(l, h)`, with the tensor of
    /// `broken` (if any) stored as `dtype` / `shape` instead.
    fn checkpoint(dir: &Path, f: impl Fn(usize, usize) -> f32, broken: Option<(usize, &str, Vec<u64>)>) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut map = serde_json::Map::new();
        for layer in 0..LAYERS {
            let layer_h = crate::hy4f_contract::layer_heads(layer);
            let (dtype, shape, count) = match &broken {
                Some((l, dtype, shape)) if *l == layer => {
                    (dtype.to_string(), shape.clone(), shape.iter().product::<u64>() as usize)
                }
                _ => ("F32".to_string(), vec![layer_h as u64], layer_h),
            };
            let start = data.len();
            for head in 0..count {
                data.extend_from_slice(&f(layer, head).to_le_bytes());
            }
            header.insert(
                key(layer),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
            );
            map.insert(key(layer), serde_json::json!("model-00001-of-00001.safetensors"));
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = std::fs::File::create(dir.join("model-00001-of-00001.safetensors")).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&data).unwrap();
        let index = serde_json::json!({"metadata": {"total_size": data.len()}, "weight_map": map});
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&index).unwrap()).unwrap();
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("hy4f-attention-sinks-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_sinks_are_read_as_stored_layer_major() {
        let dir = scratch("values");
        // Negative and positive values, so a sign change or a scale shows.
        let f = |l: usize, h: usize| (l as f32 - 38.5) * 0.25 + h as f32 / 64.0;
        checkpoint(&dir, f, None);
        let values = load(&dir).unwrap();
        assert_eq!(values.len(), LAYERS * HEADS);
        for layer in [0, 1, 20, 41] {
            let lh = crate::hy4f_contract::layer_heads(layer);
            for head in [0, lh / 2, lh - 1] {
                assert_eq!(values[layer * HEADS + head].to_bits(), f(layer, head).to_bits());
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_sink_of_another_dtype_or_length_or_a_missing_one_is_refused() {
        for (tag, broken, want) in [
            ("bf16", (5, "BF16", vec![32]), "expected F32 [32]"),
            ("short", (41, "F32", vec![31]), "expected F32 [32]"),
            ("rank2", (2, "F32", vec![1, HEADS as u64]), "expected F32 [64]"),
        ] {
            let dir = scratch(tag);
            checkpoint(&dir, |_, _| 0.5, Some(broken));
            let message = load(&dir).unwrap_err().to_string();
            assert!(message.contains(want), "{tag}: {message}");
            std::fs::remove_dir_all(&dir).unwrap();
        }
        let dir = scratch("missing");
        checkpoint(&dir, |_, _| 0.5, None);
        let index = load_index(&dir.join("model.safetensors.index.json")).unwrap();
        let mut map = index.weight_map.clone();
        map.remove(&key(40));
        assert!(load_from(&dir, &map).unwrap_err().to_string().contains("has no model.layers.40."));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_hy4_configuration_never_enters_a_path_without_sinks() {
        let what = "the BF16 research decode";
        assert!(refuse_sinkless_path(what, crate::hy4f_contract::ROUTED_SCALING, false).is_err());
        assert!(refuse_sinkless_path(what, 2.5, true).is_err());
        let message = refuse_sinkless_path(what, 2.827, true).unwrap_err().to_string();
        assert!(message.contains("passes no attention sinks"), "{message}");
        assert!(refuse_sinkless_path(what, 2.5, false).is_ok(), "a configuration without sinks may run it");
    }

    /// A one-shard checkpoint with the trunk's F32 sinks (`f(l, h)`) and the five DFly2 draft layers'
    /// BF16 sinks (`g(i, h)` rounded to BF16 by truncation, exact for the values used).
    fn checkpoint_with_dfly(dir: &Path, f: impl Fn(usize, usize) -> f32, g: impl Fn(usize, usize) -> f32, dtype: &str) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut map = serde_json::Map::new();
        let shard = "model-00001-of-00001.safetensors";
        for layer in 0..LAYERS {
            let lh = crate::hy4f_contract::layer_heads(layer);
            let start = data.len();
            for head in 0..lh {
                data.extend_from_slice(&f(layer, head).to_le_bytes());
            }
            header.insert(key(layer), serde_json::json!({"dtype": "F32", "shape": [lh], "data_offsets": [start, data.len()]}));
            map.insert(key(layer), serde_json::json!(shard));
        }
        let dfly_h = crate::hy4f_contract::DSA_HEADS as usize;
        for layer in 0..5 {
            let start = data.len();
            for head in 0..dfly_h {
                let bits = (g(layer, head).to_bits() >> 16) as u16;
                data.extend_from_slice(&bits.to_le_bytes());
            }
            header.insert(dfly_key(layer), serde_json::json!({"dtype": dtype, "shape": [dfly_h], "data_offsets": [start, data.len()]}));
            map.insert(dfly_key(layer), serde_json::json!(shard));
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = std::fs::File::create(dir.join(shard)).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&data).unwrap();
        let index = serde_json::json!({"metadata": {"total_size": data.len()}, "weight_map": map});
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&index).unwrap()).unwrap();
    }

    /// With DFly2 the decoder's table holds the trunk's 78 rows as stored and then draft layer i's
    /// BF16 sinks widened exactly at row 78 + i; a draft sink of another dtype is refused.
    #[test]
    fn the_dfly_sinks_follow_the_trunks_widened_from_bf16() {
        let dir = scratch("dfly");
        let f = |l: usize, h: usize| (l as f32 - 38.5) * 0.25 + h as f32 / 64.0;
        // Values BF16 holds exactly (a few mantissa bits), negative and positive.
        let g = |i: usize, h: usize| (h as f32 - 32.0) * 0.125 + i as f32 * 4.0;
        checkpoint_with_dfly(&dir, f, g, "BF16");
        let values = load_with_dfly(&dir).unwrap();
        assert_eq!(values.len(), ROWS_WITH_DFLY * HEADS);
        assert_eq!(values[..LAYERS * HEADS], load(&dir).unwrap()[..]);
        for i in 0..5 {
            for h in [0, 15, 31] {
                assert_eq!(values[(LAYERS + i) * HEADS + h].to_bits(), g(i, h).to_bits(), "draft {i} head {h}");
            }
        }
        assert_eq!(load_dfly(&dir).unwrap()[..], values[LAYERS * HEADS..]);
        std::fs::remove_dir_all(&dir).unwrap();
        let dir = scratch("dfly-f16");
        checkpoint_with_dfly(&dir, f, g, "F16");
        assert!(load_with_dfly(&dir).unwrap_err().to_string().contains("expected BF16 [32]"));
        std::fs::remove_dir_all(&dir).unwrap();
        // Widening: the BF16 bits in the upper half; a non-finite value or a short tensor is refused.
        let bytes: Vec<u8> = (0..HEADS as u16).flat_map(|h| (0x3f80u16 + h).to_le_bytes()).collect();
        let widened = widen_bf16_sinks("x", &bytes).unwrap();
        assert_eq!(widened[0], 1.0);
        assert_eq!(widened[1].to_bits(), 0x3f81_0000);
        let mut nan = bytes.clone();
        nan[2..4].copy_from_slice(&0x7fc0u16.to_le_bytes());
        assert!(widen_bf16_sinks("x", &nan).unwrap_err().to_string().contains("non-finite"));
        assert!(widen_bf16_sinks("x", &bytes[2..]).is_err());
    }

    #[test]
    fn a_non_finite_sink_is_refused() {
        let dir = scratch("nan");
        checkpoint(&dir, |l, h| if l == 12 && h == 3 { f32::NAN } else { 1.0 }, None);
        assert!(load(&dir).unwrap_err().to_string().contains("non-finite"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The real checkpoint (layers 0 and 77 checked against the checkpoint).
    /// Runs when HY4F_WEIGHTS names the Hy4f FP8 checkpoint directory; the expected values are
    /// read by a separate minimal parse of the shard (the header's offsets, the raw little-endian
    /// floats), so the loader is checked against the file, not against itself.
    #[test]
    fn layers_0_and_77_equal_the_checkpoint_bytes() {
        let Some(dir) = std::env::var_os("HY4F_WEIGHTS") else {
            eprintln!("HY4F_WEIGHTS unset: the real-checkpoint check is skipped");
            return;
        };
        let dir = Path::new(&dir);
        let values = load(dir).unwrap();
        let index: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json")).unwrap()).unwrap();
        for layer in [0usize, 77] {
            let name = key(layer);
            let shard = index["weight_map"][&name].as_str().unwrap();
            // Only the header and the 256 bytes of the tensor: a shard is a few GB.
            use std::io::{Read, Seek, SeekFrom};
            let mut file = std::fs::File::open(dir.join(shard)).unwrap();
            let mut word = [0u8; 8];
            file.read_exact(&mut word).unwrap();
            let n = u64::from_le_bytes(word);
            let mut text = vec![0u8; n as usize];
            file.read_exact(&mut text).unwrap();
            let header: serde_json::Value = serde_json::from_slice(&text).unwrap();
            assert_eq!(header[&name]["dtype"], "F32");
            assert_eq!(header[&name]["shape"], serde_json::json!([64]));
            file.seek(SeekFrom::Start(8 + n + header[&name]["data_offsets"][0].as_u64().unwrap())).unwrap();
            let mut bytes = vec![0u8; HEADS * 4];
            file.read_exact(&mut bytes).unwrap();
            let raw: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            for (head, want) in raw.iter().enumerate() {
                assert_eq!(values[layer * HEADS + head].to_bits(), want.to_bits(), "layer {layer} head {head}");
            }
            eprintln!(
                "layer {layer}: 64 sinks equal the checkpoint bytes (min {:.4}, max {:.4})",
                raw.iter().cloned().fold(f32::INFINITY, f32::min),
                raw.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
            );
        }
    }
}
