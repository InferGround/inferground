//! Test-only writer for a synthetic DiT checkpoint in the native sharded layout.
//!
//! The native carrier stores every tensor under its checkpoint name at its LOGICAL
//! torch shape (there is no transposed dims rewrite), so this fixture writes exactly
//! what [`crate::dit::assembly::enumerated_tensor_names`] declares. The payload
//! formula is name- and index-derived, so a wrong name or a wrong order cannot pass.
//!
//! `mutation` supports the malformed fixtures the negative tests judge:
//! `"missing"` drops `rope.inv_freq`, `"bad-shape"` shortens one block's qkv rows.

use std::fs;
use std::path::Path;

use crate::dit::assembly::{arch_inv_freq, enumerated_tensor_names};
use crate::dit::DitArch;

/// One fixture tensor: checkpoint name, logical torch shape, and its payload.
pub struct FixtureTensor {
    /// The checkpoint name.
    pub name: String,
    /// The logical torch shape (the shard's own shape).
    pub shape: Vec<usize>,
    /// The payload, in the stored order.
    pub values: Vec<f32>,
}

/// The fixture's value formula, mirrored by the Python checkers.
pub fn tensor_value(name: &str, index: usize) -> f32 {
    let bias = name.bytes().map(|b| b as u32).sum::<u32>() % 17;
    (index % 251) as f32 * 0.5 + bias as f32
}

/// Enumerate the fixture's tensors for `arch`, applying `fixture_mutation`.
pub fn fixture_tensors(arch: &DitArch, fixture_mutation: Option<&str>) -> Vec<FixtureTensor> {
    let mut tensors: Vec<FixtureTensor> = enumerated_tensor_names(arch)
        .into_iter()
        .filter(|(name, _)| !(fixture_mutation == Some("missing") && name == "rope.inv_freq"))
        .map(|(name, mut shape)| {
            if fixture_mutation == Some("bad-shape") && name == "blocks.0.attn.qkv_proj.weight" {
                // One row short: the element count no longer matches this arch's
                // enumeration, so the loader must refuse it BY NAME.
                shape[0] -= 1;
            }
            let count: usize = shape.iter().product();
            // `rope.inv_freq` is written as the ARCH's closed form rather than the
            // generic name-derived value: that is the real checkpoint's content,
            // and it is what makes `recompute-inv-freq` a registered
            // non-discriminating rewrite (code path differs, bytes cannot).
            let values: Vec<f32> = if name == "rope.inv_freq" {
                arch_inv_freq(arch)
            } else {
                (0..count).map(|i| tensor_value(&name, i)).collect()
            };
            debug_assert_eq!(values.len(), count);
            FixtureTensor {
                name,
                shape,
                values,
            }
        })
        .collect();
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    tensors
}

/// Write the fixture as one F32 safetensors shard plus its index, under `dir`.
pub fn write_store(
    dir: &Path,
    arch: &DitArch,
    fixture_mutation: Option<&str>,
) -> Result<(), String> {
    let tensors = fixture_tensors(arch, fixture_mutation);
    let mut entries = Vec::new();
    let mut payload: Vec<u8> = Vec::new();
    for tensor in &tensors {
        let begin = payload.len();
        for value in &tensor.values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        let end = payload.len();
        let dims = tensor
            .shape
            .iter()
            .map(|dim| dim.to_string())
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            "\"{}\":{{\"dtype\":\"F32\",\"shape\":[{dims}],\"data_offsets\":[{begin},{end}]}}",
            tensor.name
        ));
    }
    let header = format!("{{{}}}", entries.join(","));
    let mut file = Vec::new();
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&payload);
    const SHARD: &str = "model-00001-of-00001.safetensors";
    fs::write(dir.join(SHARD), file)
        .map_err(|error| format!("fixture shard {}: {error}", dir.join(SHARD).display()))?;
    let map = tensors
        .iter()
        .map(|tensor| format!("\"{}\":\"{SHARD}\"", tensor.name))
        .collect::<Vec<_>>()
        .join(",");
    fs::write(
        dir.join(crate::safetensors_sharded::INDEX_FILE),
        format!("{{\"weight_map\":{{{map}}}}}"),
    )
    .map_err(|error| format!("fixture index in {}: {error}", dir.display()))
}
