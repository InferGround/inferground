//! P3.3-b: the VAE tensor container -- declared shape, row-major strides and a
//! construction-time element-count check.
//!
//! Why this exists: every later VAE slice hands hand-built weight tensors and
//! activations around, and the two failure modes that matter are silent. A flat
//! buffer that is one element short must NOT be silently truncated (the twin's
//! `_structure_encfcn` reshapes and would raise; the Rust side must refuse at
//! construction), and a shape whose product overflows `usize` must not wrap into
//! a plausible-looking stride table. Both are checked once, here.
//!
//! Correspondence:
//! * the container is the Rust counterpart of the twin's plain `dict` of NumPy
//!   arrays (`scripts/mxh3/h3_ref_vae.py:419-430 (RES3D_PARAMS)`, `:433-443 (resnet3d_weights)`,
//!   `:452-458 (downsample3d_weights)`, `h3_ref_audio.py:223-252 (audio_encoder_weights)`),
//!   which is itself keyed the way the vendored C++ parameter bag is
//!   (`minimax_h3_vae_cnn.cpp`, `minimax_h3_audio_vae.cpp`);
//! * nothing here knows about H3Rand or about any specific model: the specs live
//!   in [`crate::vae::weights`].

use std::collections::BTreeMap;

/// Product of `shape` with an overflow check; `1` for a scalar (0-d) spec, the
/// same convention as `numpy.prod(()) == 1.0`.
pub fn numel(shape: &[usize]) -> Result<usize, String> {
    let mut total = 1usize;
    for &dim in shape {
        total = total
            .checked_mul(dim)
            .ok_or_else(|| format!("numel overflow for shape {shape:?}"))?;
    }
    Ok(total)
}

/// Row-major (C-order) strides for `shape`, i.e. the element offset step of each
/// axis; the last axis always steps by 1.
pub fn row_major_strides(shape: &[usize]) -> Result<Vec<usize>, String> {
    let mut strides = vec![1usize; shape.len()];
    let mut acc = 1usize;
    for axis in (0..shape.len()).rev() {
        strides[axis] = acc;
        acc = acc
            .checked_mul(shape[axis])
            .ok_or_else(|| format!("stride overflow for shape {shape:?}"))?;
    }
    Ok(strides)
}

/// One named tensor: a declared shape, its row-major strides and the payload.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    name: String,
    shape: Vec<usize>,
    strides: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    /// The bag key this tensor is stored under.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The declared shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The row-major strides of [`Self::shape`].
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    /// The flat, row-major payload.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Flat element count (`== numel(shape)` by construction).
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// True for an empty tensor (a 0-d scalar is NOT empty: it holds one value).
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Flat offset of a multi-index, bounds-checked per axis.
    pub fn offset_of(&self, index: &[usize]) -> Result<usize, String> {
        if index.len() != self.shape.len() {
            return Err(format!(
                "{}: index {index:?} has rank {} but the shape is {:?}",
                self.name,
                index.len(),
                self.shape
            ));
        }
        let mut offset = 0usize;
        for (axis, &i) in index.iter().enumerate() {
            if i >= self.shape[axis] {
                return Err(format!(
                    "{}: index {index:?} is out of range for shape {:?}",
                    self.name, self.shape
                ));
            }
            offset += i * self.strides[axis];
        }
        Ok(offset)
    }

    /// The value at a multi-index.
    pub fn at(&self, index: &[usize]) -> Result<f32, String> {
        let offset = self.offset_of(index)?;
        self.data
            .get(offset)
            .copied()
            .ok_or_else(|| format!("{}: offset {offset} outside payload", self.name))
    }
}

/// A key -> [`Tensor`] bag keyed exactly like the vendored C++ parameter bag and
/// the Python twin's weight dict.
///
/// `BTreeMap` on purpose: [`Self::keys`] is then a stable sorted order, so the
/// emitter's output and any digest over it are reproducible.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TensorBag {
    tensors: BTreeMap<String, Tensor>,
}

impl TensorBag {
    /// An empty bag.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert one tensor, validating the declared shape against the payload.
    ///
    /// Errors (never truncates, never pads):
    /// * `numel(shape) != data.len()` -- the payload is one element short/long;
    /// * a duplicate key -- a later slice must not silently shadow an earlier
    ///   tensor, because the golden pins values and a shadowed entry would look
    ///   like a wrong number rather than a wrong bag;
    /// * a shape whose product overflows.
    pub fn insert(&mut self, name: &str, shape: &[usize], data: Vec<f32>) -> Result<(), String> {
        if name.is_empty() {
            return Err("tensor name must not be empty".to_string());
        }
        if self.tensors.contains_key(name) {
            return Err(format!("duplicate tensor key: {name}"));
        }
        let expected = numel(shape)?;
        if expected != data.len() {
            return Err(format!(
                "{name}: payload has {} elements but the declared shape {shape:?} needs {expected}",
                data.len()
            ));
        }
        let strides = row_major_strides(shape)?;
        self.tensors.insert(
            name.to_string(),
            Tensor {
                name: name.to_string(),
                shape: shape.to_vec(),
                strides,
                data,
            },
        );
        Ok(())
    }

    /// Re-declare one tensor's shape without touching its payload (P4.3-e).
    ///
    /// The checkpoint stores some tensors with singleton axes the graph drops
    /// (`decoder.register_tokens` is `[1, 4, 2048]` on disk and `[4, 2048]` in the
    /// graph), so the loader has to read the same bytes under the graph's shape.
    /// The payload is authoritative and `numel` is checked, so this cannot invent
    /// or drop a value; only the shape and its stride table change.
    pub fn reshape(&mut self, name: &str, shape: &[usize]) -> Result<(), String> {
        let expected = numel(shape)?;
        let tensor = self
            .tensors
            .get_mut(name)
            .ok_or_else(|| format!("tensor not found in bag: {name}"))?;
        if expected != tensor.data.len() {
            return Err(format!(
                "{name}: cannot reshape {} element(s) to {shape:?} ({expected} element(s))",
                tensor.data.len()
            ));
        }
        tensor.strides = row_major_strides(shape)?;
        tensor.shape = shape.to_vec();
        Ok(())
    }

    /// Look one tensor up by key.
    pub fn get(&self, name: &str) -> Result<&Tensor, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found in bag: {name}"))
    }

    /// Whether the bag holds `name`.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The bag's keys, sorted.
    pub fn keys(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }

    /// Number of tensors in the bag.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the bag holds no tensors.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Total number of `f32` elements across every tensor.
    pub fn total_elems(&self) -> usize {
        self.tensors.values().map(Tensor::len).sum()
    }

    /// Re-check every tensor's shape/payload agreement and stride table.
    ///
    /// [`Self::insert`] already enforces this, so a failure here means the bag
    /// was built around the constructor (or mutated in a test); it exists so the
    /// emitter can assert the invariant on the object it is about to write.
    pub fn validate(&self) -> Result<(), String> {
        for tensor in self.tensors.values() {
            let expected = numel(&tensor.shape)?;
            if expected != tensor.data.len() {
                return Err(format!(
                    "{}: payload has {} elements but the declared shape {:?} needs {expected}",
                    tensor.name,
                    tensor.data.len(),
                    tensor.shape
                ));
            }
            let strides = row_major_strides(&tensor.shape)?;
            if strides != tensor.strides {
                return Err(format!("{}: stale stride table", tensor.name));
            }
        }
        Ok(())
    }

    /// How many tensors change when each element is rounded through bfloat16 and
    /// back. Zero would mean the bag carries no information below bf16
    /// precision; the H3 weight bags are `f32` islands (contract C4), so the
    /// count must be non-zero and this is the constructive half of the "stored
    /// as f32, not bf16" assertion.
    pub fn tensors_changed_by_bf16_roundtrip(&self) -> usize {
        self.tensors
            .values()
            .filter(|tensor| {
                tensor
                    .data
                    .iter()
                    .any(|&v| crate::dit::dtype::round_bf16(v).to_bits() != v.to_bits())
            })
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strides_are_row_major_and_numel_matches_the_product() {
        assert_eq!(row_major_strides(&[2, 3, 4]).unwrap(), vec![12, 4, 1]);
        assert_eq!(row_major_strides(&[5]).unwrap(), vec![1]);
        assert_eq!(row_major_strides(&[]).unwrap(), Vec::<usize>::new());
        assert_eq!(numel(&[2, 3, 4]).unwrap(), 24);
        assert_eq!(numel(&[]).unwrap(), 1);
        assert_eq!(numel(&[0, 7]).unwrap(), 0);
    }

    #[test]
    fn numel_and_strides_refuse_to_overflow() {
        let huge = [usize::MAX, 2];
        assert!(numel(&huge).is_err());
        assert!(row_major_strides(&huge).is_err());
        let message = numel(&huge).unwrap_err();
        assert!(message.contains("overflow"), "message was {message}");
    }

    #[test]
    fn a_short_or_long_payload_is_an_error_and_is_never_truncated() {
        let mut bag = TensorBag::new();
        let err = bag
            .insert("conv1.weight", &[2, 3], vec![0.0; 5])
            .unwrap_err();
        assert!(err.contains("5 elements"), "message was {err}");
        assert!(err.contains("needs 6"), "message was {err}");
        assert!(bag.is_empty(), "a rejected insert must not land in the bag");

        let err = bag
            .insert("conv1.weight", &[2, 3], vec![0.0; 7])
            .unwrap_err();
        assert!(err.contains("7 elements"), "message was {err}");
        assert!(bag.is_empty());

        bag.insert("conv1.weight", &[2, 3], vec![1.0; 6]).unwrap();
        assert_eq!(bag.len(), 1);
        assert_eq!(bag.total_elems(), 6);
    }

    #[test]
    fn a_duplicate_key_is_an_error_rather_than_a_shadow() {
        let mut bag = TensorBag::new();
        bag.insert("norm.weight", &[4], vec![1.0; 4]).unwrap();
        let err = bag.insert("norm.weight", &[4], vec![2.0; 4]).unwrap_err();
        assert!(err.contains("duplicate"), "message was {err}");
        assert_eq!(bag.get("norm.weight").unwrap().data(), &[1.0; 4]);
    }

    #[test]
    fn lookup_and_indexing_are_bounds_checked() {
        let mut bag = TensorBag::new();
        bag.insert("t", &[2, 3], (0..6).map(|v| v as f32).collect())
            .unwrap();
        let tensor = bag.get("t").unwrap();
        assert_eq!(tensor.strides(), &[3, 1]);
        assert_eq!(tensor.at(&[1, 2]).unwrap(), 5.0);
        assert_eq!(tensor.offset_of(&[1, 2]).unwrap(), 5);
        assert!(tensor.at(&[2, 0]).is_err());
        assert!(tensor.at(&[0, 3]).is_err());
        assert!(tensor.at(&[0]).is_err());
        assert!(bag.get("missing").is_err());
        assert!(bag.validate().is_ok());
    }

    #[test]
    fn bf16_roundtrip_is_visible_in_an_f32_weight_bag() {
        let mut bag = TensorBag::new();
        bag.insert("w", &[4], vec![0.1, 0.2, 1.0 / 3.0, 0.1 + 0.2])
            .unwrap();
        assert_eq!(bag.tensors_changed_by_bf16_roundtrip(), 1);

        // A tensor whose values are all exact bf16 keeps the counter honest.
        let mut exact = TensorBag::new();
        exact.insert("w", &[3], vec![0.5, 1.0, -2.0]).unwrap();
        assert_eq!(exact.tensors_changed_by_bf16_roundtrip(), 0);
    }
}
