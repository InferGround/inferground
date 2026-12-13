//! P4.3-c fixtures: synthetic checkpoints in the REAL formats, for a geometry
//! whose tensors are small enough to carry in memory.
//!
//! The real checkpoint is 43 GB and lives on the machine, so a loader cannot be
//! judged against it in the sandbox. What CAN be judged is the mapping: names,
//! halves, weight-norm folds and the refusals. These helpers build a manifest and
//! a safetensors file from the very bag the graph consumes, with per-tensor
//! values that make every mapping observable (`fixture_value` mixes the key and
//! the element index, so a wrong key or a wrong order cannot pass).
//!
//! They are production-adjacent because the DRIVER uses them too, so they are not
//! `#[cfg(test)]`; they carry no model behaviour.

use std::collections::BTreeMap;

use crate::vae::load::bag_keys;
use crate::vae::manifest::ManifestEntry;
use crate::vae::mapper::Half;
use crate::vae::tensors::{numel, TensorBag};

/// The value a fixture tensor carries at flat index `index`.
///
/// Observable on purpose: it depends on the key and on the index, so a swapped
/// key, a transposed payload or a skipped fold all move bytes.
pub fn fixture_value(key: &str, index: usize) -> f32 {
    let seed: u32 = key.bytes().fold(2166136261u32, |acc, byte| {
        (acc ^ byte as u32).wrapping_mul(16777619)
    });
    let raw = seed.wrapping_mul(2654435761).wrapping_add(index as u32);
    ((raw % 20_000) as f32 - 10_000.0) / 10_000.0
}

/// The observable values of a tensor of `shape`.
pub fn fixture_values(key: &str, shape: &[usize]) -> Vec<f32> {
    let count = numel(shape).expect("fixture shape");
    (0..count).map(|index| fixture_value(key, index)).collect()
}

/// The checkpoint name a local key is spelled with for `half`'s primary prefix.
pub fn checkpoint_name(half: Half, local: &str) -> String {
    let prefix = match half {
        Half::Decoder => "decoder.",
        Half::Encoder => "encoder.",
    };
    format!("{prefix}{local}")
}

/// Build a manifest for `bag`'s keys, spelled the way `half` spells them.
///
/// The strings are leaked because [`ManifestEntry`] holds `&'static str`: a
/// fixture outlives every use, so this is deliberate and bounded.
pub fn reduced_manifest(bag: &TensorBag, half: Half) -> Vec<ManifestEntry> {
    let mut entries = Vec::new();
    for key in bag_keys(bag) {
        let shape = bag.get(&key).expect("key").shape().to_vec();
        let name: &'static str = Box::leak(checkpoint_name(half, &key).into_boxed_str());
        let shape: &'static [usize] = Box::leak(shape.into_boxed_slice());
        entries.push(ManifestEntry {
            name,
            dtype: "F32",
            shape,
        });
    }
    entries
}

/// One safetensors tensor: a name, a shape and its payload.
pub struct FixtureTensor {
    /// The checkpoint name.
    pub name: String,
    /// The shape.
    pub shape: Vec<usize>,
    /// The payload, row-major.
    pub data: Vec<f32>,
}

/// Serialise tensors as a real (F32) safetensors file.
pub fn safetensors(tensors: &[FixtureTensor]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut body: Vec<u8> = Vec::new();
    for (index, tensor) in tensors.iter().enumerate() {
        if index > 0 {
            header.push(',');
        }
        let start = body.len();
        for value in &tensor.data {
            body.extend_from_slice(&value.to_le_bytes());
        }
        let dims: Vec<String> = tensor.shape.iter().map(|d| d.to_string()).collect();
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            tensor.name,
            dims.join(","),
            start,
            body.len()
        ));
    }
    header.push('}');
    let mut out = Vec::new();
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&body);
    out
}

/// How a fixture deliberately gets the mapping wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixtureMutation {
    /// The honest fixture.
    None,
    /// Write the weight-norm pair's `v` where the graph expects the folded
    /// `weight` (i.e. skip the fold).
    SkipFold,
    /// Spell every key without its prefix.
    DropPrefix,
    /// Write each tensor's payload in column-major order.
    TransposePayload,
    /// Swap two tensors' payloads (same shapes, wrong keys).
    SwapPayloads,
    /// Spell every key with the OTHER half's prefix, which this manifest does not
    /// carry: the mapping must refuse by name.
    WrongHalf,
}

impl FixtureMutation {
    /// Parse a mutation name (the driver's `--mutation` argument).
    pub fn parse(name: &str) -> Result<FixtureMutation, String> {
        match name {
            "none" => Ok(FixtureMutation::None),
            "skip-fold" => Ok(FixtureMutation::SkipFold),
            "drop-prefix" => Ok(FixtureMutation::DropPrefix),
            "transpose-payload" => Ok(FixtureMutation::TransposePayload),
            "swap-payloads" => Ok(FixtureMutation::SwapPayloads),
            "wrong-half" => Ok(FixtureMutation::WrongHalf),
            other => Err(format!("unknown fixture mutation {other:?}")),
        }
    }
}

/// Build the fixture manifest + file for `bag`, applying `mutation`.
///
/// A weight-norm pair is emitted for the LAST `*.weight` key so the fold path is
/// exercised; every other key is emitted directly.
/// A fixture and the payloads the HONEST mapping must produce.
pub struct Fixture {
    /// The synthetic manifest (shapes and spellings of this fixture).
    pub manifest: Vec<ManifestEntry>,
    /// The synthetic safetensors file.
    pub bytes: Vec<u8>,
    /// Per local key, the payload the graph must end up holding.
    pub expected: BTreeMap<String, Vec<f32>>,
}

pub fn build_fixture(bag: &TensorBag, half: Half, mutation: FixtureMutation) -> Fixture {
    let mut entries: Vec<ManifestEntry> = Vec::new();
    let mut tensors: Vec<FixtureTensor> = Vec::new();
    let mut expected: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    collect(
        bag,
        half,
        mutation,
        &mut entries,
        &mut tensors,
        &mut expected,
    );
    Fixture {
        manifest: entries,
        bytes: safetensors(&tensors),
        expected,
    }
}

/// Two bags of the SAME domain file (a decoder and that domain's encoder) in one
/// fixture: the real checkpoint ships both halves in one safetensors file.
pub fn build_fixture_pair(
    first: &TensorBag,
    first_half: Half,
    second: &TensorBag,
    second_half: Half,
    mutation: FixtureMutation,
) -> Fixture {
    let mut entries: Vec<ManifestEntry> = Vec::new();
    let mut tensors: Vec<FixtureTensor> = Vec::new();
    let mut expected: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    collect(
        first,
        first_half,
        mutation,
        &mut entries,
        &mut tensors,
        &mut expected,
    );
    collect(
        second,
        second_half,
        mutation,
        &mut entries,
        &mut tensors,
        &mut expected,
    );
    Fixture {
        manifest: entries,
        bytes: safetensors(&tensors),
        expected,
    }
}

fn collect(
    bag: &TensorBag,
    half: Half,
    mutation: FixtureMutation,
    entries: &mut Vec<ManifestEntry>,
    tensors: &mut Vec<FixtureTensor>,
    expected: &mut BTreeMap<String, Vec<f32>>,
) {
    let keys = bag_keys(bag);
    let fold_key = keys
        .iter()
        .rev()
        .find(|key| key.ends_with(".weight"))
        .cloned();

    for key in &keys {
        let shape = bag.get(key).expect("key").shape().to_vec();
        let data = fixture_values(key, &shape);
        if Some(key) == fold_key.as_ref() {
            let base = key.strip_suffix(".weight").expect("weight key");
            let dim0 = *shape.first().unwrap_or(&1);
            let g_shape = vec![dim0, 1, 1];
            let g = fixture_values(&format!("{base}.weight_g"), &g_shape);
            let v = data;
            let prefix = written_prefix(half, mutation);
            let direct_name: &'static str = Box::leak(format!("{prefix}{key}").into_boxed_str());
            let g_name: &'static str =
                Box::leak(format!("{prefix}{base}.weight_g").into_boxed_str());
            let v_name: &'static str =
                Box::leak(format!("{prefix}{base}.weight_v").into_boxed_str());
            let expected_value = crate::vae::weights::materialize_weight_norm(&g, &v, dim0)
                .expect("fold the expected value");
            let direct_shape: &'static [usize] = Box::leak(shape.clone().into_boxed_slice());
            let g_shape: &'static [usize] = Box::leak(g_shape.clone().into_boxed_slice());
            let v_shape: &'static [usize] = Box::leak(shape.clone().into_boxed_slice());
            if mutation == FixtureMutation::SkipFold {
                // The file carries a DIRECT `weight` whose payload is `v`, plus
                // the pair's `g`: the honest mapping folds them, so a loader that
                // skips the fold reads `v` and disagrees.
                entries.push(ManifestEntry {
                    name: direct_name,
                    dtype: "F32",
                    shape: direct_shape,
                });
                entries.push(ManifestEntry {
                    name: g_name,
                    dtype: "F32",
                    shape: g_shape,
                });
                tensors.push(FixtureTensor {
                    name: direct_name.to_string(),
                    shape: shape.clone(),
                    data: v.clone(),
                });
                tensors.push(FixtureTensor {
                    name: g_name.to_string(),
                    shape: g_shape.to_vec(),
                    data: g,
                });
                expected.insert(key.clone(), expected_value);
                continue;
            }
            entries.push(ManifestEntry {
                name: g_name,
                dtype: "F32",
                shape: g_shape,
            });
            entries.push(ManifestEntry {
                name: v_name,
                dtype: "F32",
                shape: v_shape,
            });
            let v_payload = if mutation == FixtureMutation::TransposePayload {
                transpose(&v, &shape)
            } else {
                v.clone()
            };
            tensors.push(FixtureTensor {
                name: g_name.to_string(),
                shape: g_shape.to_vec(),
                data: g,
            });
            tensors.push(FixtureTensor {
                name: v_name.to_string(),
                shape: shape.clone(),
                data: v_payload,
            });
            expected.insert(key.clone(), expected_value);
            continue;
        }
        let name = format!("{}{key}", written_prefix(half, mutation));
        let name: &'static str = Box::leak(name.into_boxed_str());
        let shape_static: &'static [usize] = Box::leak(shape.clone().into_boxed_slice());
        entries.push(ManifestEntry {
            name,
            dtype: "F32",
            shape: shape_static,
        });
        expected.insert(key.clone(), data.clone());
        let payload = if mutation == FixtureMutation::TransposePayload {
            transpose(&data, &shape)
        } else {
            data
        };
        tensors.push(FixtureTensor {
            name: name.to_string(),
            shape,
            data: payload,
        });
    }

    if mutation == FixtureMutation::SwapPayloads && tensors.len() >= 2 {
        let (a, b) = (tensors[0].data.clone(), tensors[1].data.clone());
        if a.len() == b.len() {
            tensors[0].data = b;
            tensors[1].data = a;
        }
    }
}

fn prefix_of(half: Half) -> &'static str {
    match half {
        Half::Decoder => "decoder.",
        Half::Encoder => "encoder.",
    }
}

/// The prefix the fixture actually writes: `WrongHalf` swaps it.
fn written_prefix(half: Half, mutation: FixtureMutation) -> &'static str {
    match (half, mutation) {
        (_, FixtureMutation::DropPrefix) => "",
        (Half::Decoder, FixtureMutation::WrongHalf) => "encoder.",
        (Half::Encoder, FixtureMutation::WrongHalf) => "decoder.",
        (half, _) => prefix_of(half),
    }
}

fn transpose(data: &[f32], shape: &[usize]) -> Vec<f32> {
    if shape.len() != 2 {
        return data.to_vec();
    }
    let (rows, cols) = (shape[0], shape[1]);
    let mut out = vec![0.0f32; data.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}
