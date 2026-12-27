//! Hy4f's iHC weights (iHC stage A).
//!
//! Hy4f's residual is `HC_MULT` (4) streams of `HIDDEN` (6144). Every main layer has two pre sets,
//! one before attention and one before the MLP,
//! `model.layers.L.{hc_attn_layer,hc_mlp_layer}.hc_pre.{hc_fn, hc_base, hc_scale}` (float32
//! `[8, 24576]`, `[8]`, `[2]`), and the model has one head set before the final norm,
//! `model.hc_head.{hc_head_fn, hc_head_base, hc_head_scale}` (float32 `[4, 24576]`, `[4]`, `[1]`).
//! With `flat` one row's 4 streams concatenated (24576 values), `r = rsqrt(mean(flat^2) +
//! rms_norm_eps)` and `m = (flat . hc_fn^T) * r`, a pre set gives the pre gates
//! `sigmoid(m[0..4] * hc_scale[0] + hc_base[0..4]) + hc_eps` and the post gates
//! `hc_magnitude * sigmoid(m[4..8] * hc_scale[1] + hc_base[4..8]) + hc_eps`; the head set gives
//! `sigmoid(m * hc_head_scale[0] + hc_head_base) + hc_eps` (the numbers are
//! `crate::hy4f_contract`'s).
//!
//! They are read like the attention sinks (`crate::attention_sinks`): straight from the shards the
//! checkpoint index names, bypassing the weight registry, and held on the host exactly as stored.
//! Exactly `LAYERS x 2` pre sets and one head set are accepted; the reader refuses, by name, an hc
//! tensor it does not know (another field, a layer outside `0..LAYERS`), two names for one tensor
//! (a second spelling of the layer number in the index, or a second shard declaring it), a
//! missing one, another dtype or shape, and a non-finite value. The index parser keeps one entry
//! per name, so a name repeated inside the index JSON is not visible here.
//!
//! The DFly layers (`model.dfly_layers.*`) belong to speculation (P5); the official checkpoint
//! gives them no hc tensor and this reader ignores any. Nothing in the forward reads these
//! weights yet (the iHC runtime wires them).
use std::collections::BTreeMap;
use std::path::Path;

use hy4f_kernels::host::DeviceBuf;

use crate::weights::safetensors::{load_index, read_shard_header, read_tensor_bytes, Dtype, Shard};
use crate::{Error, Result};

/// Main layers, each with an attention and an MLP pre set.
pub const LAYERS: usize = crate::hy4f_contract::LAYERS as usize;
/// Residual streams.
pub const HC_MULT: usize = crate::hy4f_contract::HC_MULT as usize;
/// Row length of every hc_fn: the flattened residual.
pub const HC_DIM: usize = crate::hy4f_contract::HC_DIM;
/// Rows of a pre set's hc_fn: `HC_MULT` pre gates, then `HC_MULT` post gates.
pub const PRE_ROWS: usize = 2 * HC_MULT;
/// A pre set's hc_scale: the pre gates' scale, then the post gates'.
pub const PRE_SCALES: usize = 2;
/// Rows of the head's hc_head_fn: one gate per stream.
pub const HEAD_ROWS: usize = HC_MULT;
/// The head's hc_head_scale.
pub const HEAD_SCALES: usize = 1;
/// Pre sets of the checkpoint: two per layer.
pub const PRE_SETS: usize = LAYERS * 2;
/// hc tensors of the checkpoint: three per pre set, three for the head.
pub const TENSORS: usize = (PRE_SETS + 1) * 3;

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("ihc weights: {message}"))
}

/// The sublayer a pre set stands before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HcPart {
    Attn,
    Mlp,
}

impl HcPart {
    /// Both parts, in a layer's order.
    pub const ALL: [HcPart; 2] = [HcPart::Attn, HcPart::Mlp];

    /// The checkpoint module of this part's pre set.
    pub fn module(self) -> &'static str {
        match self {
            HcPart::Attn => "hc_attn_layer",
            HcPart::Mlp => "hc_mlp_layer",
        }
    }
}

/// The position of a pre set in the layer-major arrays (`IhcWeights::pre_fn_all` and the device
/// buffers): `layer * 2`, plus one for the MLP's.
pub fn pre_set(layer: usize, part: HcPart) -> usize {
    layer * 2 + part as usize
}

/// One tensor of a set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Field {
    Fn,
    Base,
    Scale,
}

impl Field {
    const ALL: [Field; 3] = [Field::Fn, Field::Base, Field::Scale];
}

/// One hc tensor of the checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Slot {
    Pre { layer: usize, part: HcPart, field: Field },
    Head(Field),
}

impl Slot {
    /// Every slot, in the checkpoint's order: layer-major, attention before MLP, then the head.
    fn all() -> Vec<Slot> {
        let mut slots = Vec::with_capacity(TENSORS);
        for layer in 0..LAYERS {
            for part in HcPart::ALL {
                slots.extend(Field::ALL.map(|field| Slot::Pre { layer, part, field }));
            }
        }
        slots.extend(Field::ALL.map(Slot::Head));
        slots
    }

    /// The checkpoint name.
    fn name(self) -> String {
        match self {
            Slot::Pre { layer, part, field } => {
                let field = match field {
                    Field::Fn => "hc_fn",
                    Field::Base => "hc_base",
                    Field::Scale => "hc_scale",
                };
                format!("model.layers.{layer}.{}.hc_pre.{field}", part.module())
            }
            Slot::Head(Field::Fn) => "model.hc_head.hc_head_fn".into(),
            Slot::Head(Field::Base) => "model.hc_head.hc_head_base".into(),
            Slot::Head(Field::Scale) => "model.hc_head.hc_head_scale".into(),
        }
    }

    /// The stored shape for hc_fn rows of `hc_dim` values.
    fn shape(self, hc_dim: usize) -> Vec<u64> {
        let dims: &[usize] = match self {
            Slot::Pre { field: Field::Fn, .. } => &[PRE_ROWS, hc_dim],
            Slot::Pre { field: Field::Base, .. } => &[PRE_ROWS],
            Slot::Pre { field: Field::Scale, .. } => &[PRE_SCALES],
            Slot::Head(Field::Fn) => &[HEAD_ROWS, hc_dim],
            Slot::Head(Field::Base) => &[HEAD_ROWS],
            Slot::Head(Field::Scale) => &[HEAD_SCALES],
        };
        dims.iter().map(|&d| d as u64).collect()
    }

    /// The slot a checkpoint name spells, with any layer number (also one with leading zeros or
    /// outside `0..LAYERS`; the census refuses those); `None` for any other name.
    fn parse(name: &str) -> Option<Slot> {
        if let Some(field) = name.strip_prefix("model.hc_head.") {
            return match field {
                "hc_head_fn" => Some(Slot::Head(Field::Fn)),
                "hc_head_base" => Some(Slot::Head(Field::Base)),
                "hc_head_scale" => Some(Slot::Head(Field::Scale)),
                _ => None,
            };
        }
        let parts: Vec<&str> = name.strip_prefix("model.layers.")?.split('.').collect();
        let [layer, module, "hc_pre", field] = parts.as_slice() else {
            return None;
        };
        if layer.is_empty() || !layer.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let layer = layer.parse().ok()?;
        let part = HcPart::ALL.into_iter().find(|p| p.module() == *module)?;
        let field = match *field {
            "hc_fn" => Field::Fn,
            "hc_base" => Field::Base,
            "hc_scale" => Field::Scale,
            _ => return None,
        };
        Some(Slot::Pre { layer, part, field })
    }
}

/// Whether `name` belongs to the iHC family this reader owns: any name with a component starting
/// with `hc_`, outside the DFly layers.
fn is_hc_name(name: &str) -> bool {
    !name.starts_with("model.dfly_layers.") && name.split('.').any(|c| c.starts_with("hc_"))
}

/// Check the index's hc names: each known, one name per slot, in its canonical spelling, every
/// slot present (so exactly `TENSORS` of them).
fn census(weight_map: &BTreeMap<String, String>) -> Result<()> {
    let mut found: BTreeMap<Slot, &str> = BTreeMap::new();
    let mut listed = 0usize;
    for name in weight_map.keys().filter(|n| is_hc_name(n)) {
        listed += 1;
        let slot = match Slot::parse(name) {
            Some(Slot::Pre { layer, .. }) if layer >= LAYERS => {
                return Err(error(format!(
                    "the checkpoint index lists {name}, of layer {layer}; the model has layers 0..{}",
                    LAYERS - 1
                )))
            }
            Some(slot) => slot,
            None => {
                return Err(error(format!(
                    "the checkpoint index lists {name}, which is not an iHC tensor of this reader \
                     (model.layers.L.{{hc_attn_layer,hc_mlp_layer}}.hc_pre.{{hc_fn,hc_base,hc_scale}}, \
                     model.hc_head.{{hc_head_fn,hc_head_base,hc_head_scale}})"
                )))
            }
        };
        if let Some(first) = found.insert(slot, name) {
            return Err(error(format!("duplicate: {first} and {name} both name {}", slot.name())));
        }
    }
    for slot in Slot::all() {
        match found.get(&slot) {
            None => {
                return Err(error(format!(
                    "the checkpoint index has no {} ({listed} of {TENSORS} hc tensors listed)",
                    slot.name()
                )))
            }
            Some(name) if *name != slot.name() => {
                return Err(error(format!("{name} is not the canonical spelling {}", slot.name())))
            }
            Some(_) => {}
        }
    }
    if listed != TENSORS {
        return Err(error(format!("the checkpoint index lists {listed} hc tensors, expected {TENSORS}")));
    }
    Ok(())
}

/// One pre set, as stored.
#[derive(Clone, Copy, Debug)]
pub struct HcPre<'a> {
    /// `hc_fn`, row-major `[PRE_ROWS, HC_DIM]`: rows `0..HC_MULT` give the pre gates, the rest the
    /// post gates.
    pub hc_fn: &'a [f32],
    /// `hc_base`: the pre gates' biases, then the post gates'.
    pub hc_base: &'a [f32; PRE_ROWS],
    /// `hc_scale`: the pre gates' scale, then the post gates'.
    pub hc_scale: &'a [f32; PRE_SCALES],
}

/// The head set, as stored.
#[derive(Clone, Copy, Debug)]
pub struct HcHead<'a> {
    /// `hc_head_fn`, row-major `[HEAD_ROWS, HC_DIM]`: one row per stream.
    pub hc_fn: &'a [f32],
    /// `hc_head_base`.
    pub hc_base: &'a [f32; HEAD_ROWS],
    /// `hc_head_scale`.
    pub hc_scale: &'a [f32; HEAD_SCALES],
}

/// Every iHC weight of the checkpoint on the host, float32 as stored. The pre sets are held
/// layer-major in three arrays (a set's position is [`pre_set`]), so each array uploads as one
/// copy.
#[derive(Clone, Debug, PartialEq)]
pub struct IhcWeights {
    /// The hc_fn row length: `HC_DIM`, except in this module's tests.
    hc_dim: usize,
    /// `[PRE_SETS][PRE_ROWS][hc_dim]`.
    pre_fn: Vec<f32>,
    /// `[PRE_SETS][PRE_ROWS]`.
    pre_base: Vec<f32>,
    /// `[PRE_SETS][PRE_SCALES]`.
    pre_scale: Vec<f32>,
    /// `[HEAD_ROWS][hc_dim]`.
    head_fn: Vec<f32>,
    head_base: [f32; HEAD_ROWS],
    head_scale: [f32; HEAD_SCALES],
}

impl IhcWeights {
    fn zeroed(hc_dim: usize) -> Self {
        IhcWeights {
            hc_dim,
            pre_fn: vec![0.0; PRE_SETS * PRE_ROWS * hc_dim],
            pre_base: vec![0.0; PRE_SETS * PRE_ROWS],
            pre_scale: vec![0.0; PRE_SETS * PRE_SCALES],
            head_fn: vec![0.0; HEAD_ROWS * hc_dim],
            head_base: [0.0; HEAD_ROWS],
            head_scale: [0.0; HEAD_SCALES],
        }
    }

    fn slot_mut(&mut self, slot: Slot) -> &mut [f32] {
        let rows = PRE_ROWS * self.hc_dim;
        match slot {
            Slot::Pre { layer, part, field } => {
                let set = pre_set(layer, part);
                match field {
                    Field::Fn => &mut self.pre_fn[set * rows..][..rows],
                    Field::Base => &mut self.pre_base[set * PRE_ROWS..][..PRE_ROWS],
                    Field::Scale => &mut self.pre_scale[set * PRE_SCALES..][..PRE_SCALES],
                }
            }
            Slot::Head(Field::Fn) => &mut self.head_fn,
            Slot::Head(Field::Base) => &mut self.head_base,
            Slot::Head(Field::Scale) => &mut self.head_scale,
        }
    }

    /// The pre set before `part` of layer `layer`; a layer outside `0..LAYERS` is refused.
    pub fn pre(&self, layer: usize, part: HcPart) -> Result<HcPre<'_>> {
        if layer >= LAYERS {
            return Err(error(format!("no pre set for layer {layer}; the model has layers 0..{}", LAYERS - 1)));
        }
        let set = pre_set(layer, part);
        let rows = PRE_ROWS * self.hc_dim;
        Ok(HcPre {
            hc_fn: &self.pre_fn[set * rows..][..rows],
            hc_base: self.pre_base[set * PRE_ROWS..][..PRE_ROWS].try_into().expect("PRE_ROWS values"),
            hc_scale: self.pre_scale[set * PRE_SCALES..][..PRE_SCALES].try_into().expect("PRE_SCALES values"),
        })
    }

    /// The head set.
    pub fn head(&self) -> HcHead<'_> {
        HcHead { hc_fn: &self.head_fn, hc_base: &self.head_base, hc_scale: &self.head_scale }
    }

    /// Every pre set's hc_fn, `[PRE_SETS][PRE_ROWS][HC_DIM]` row-major.
    pub fn pre_fn_all(&self) -> &[f32] {
        &self.pre_fn
    }

    /// Every pre set's hc_base, `[PRE_SETS][PRE_ROWS]`.
    pub fn pre_base_all(&self) -> &[f32] {
        &self.pre_base
    }

    /// Every pre set's hc_scale, `[PRE_SETS][PRE_SCALES]`.
    pub fn pre_scale_all(&self) -> &[f32] {
        &self.pre_scale
    }

    /// Copy every array to the current device, one buffer per array in the host layout, with the
    /// engine's blocking small-upload helpers (`DeviceBuf::alloc`, `DeviceBuf::write`): the
    /// sources may be dropped on return. The helpers refuse inside a graph capture and in a
    /// build without CUDA. Not called yet: the iHC runtime will own the result.
    pub fn upload(&self) -> Result<IhcDevice> {
        fn put(what: &str, values: &[f32]) -> Result<DeviceBuf> {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut buffer = DeviceBuf::alloc(bytes.len()).map_err(|e| error(format!("upload {what}: {e}")))?;
            buffer.write(0, &bytes).map_err(|e| error(format!("upload {what}: {e}")))?;
            Ok(buffer)
        }
        Ok(IhcDevice {
            pre_fn: put("hc_fn", &self.pre_fn)?,
            pre_base: put("hc_base", &self.pre_base)?,
            pre_scale: put("hc_scale", &self.pre_scale)?,
            head_fn: put("hc_head_fn", &self.head_fn)?,
            head_base: put("hc_head_base", &self.head_base)?,
            head_scale: put("hc_head_scale", &self.head_scale)?,
        })
    }
}

/// The iHC weights on one device ([`IhcWeights::upload`]), float32 in the host arrays' layout:
/// a pre set's hc_fn starts `pre_set(layer, part) * PRE_ROWS * HC_DIM` values into `pre_fn`, its
/// hc_base `pre_set * PRE_ROWS` into `pre_base`, its hc_scale `pre_set * PRE_SCALES` into
/// `pre_scale`.
pub struct IhcDevice {
    pub pre_fn: DeviceBuf,
    pub pre_base: DeviceBuf,
    pub pre_scale: DeviceBuf,
    pub head_fn: DeviceBuf,
    pub head_base: DeviceBuf,
    pub head_scale: DeviceBuf,
}

/// Every iHC weight, read from the checkpoint directory `checkpoint` (its
/// `model.safetensors.index.json` and the shards it names) and checked as the module comment says.
pub fn load(checkpoint: &Path) -> Result<IhcWeights> {
    load_rows(checkpoint, HC_DIM)
}

fn load_rows(checkpoint: &Path, hc_dim: usize) -> Result<IhcWeights> {
    let index = load_index(&checkpoint.join("model.safetensors.index.json"))?;
    load_from(checkpoint, &index.weight_map, hc_dim)
}

fn load_from(checkpoint: &Path, weight_map: &BTreeMap<String, String>, hc_dim: usize) -> Result<IhcWeights> {
    census(weight_map)?;
    let slots = Slot::all();
    // Each shard's header once; every hc name a shard declares must be listed under that shard.
    let mut headers: BTreeMap<&str, Shard> = BTreeMap::new();
    for slot in &slots {
        let shard = weight_map[&slot.name()].as_str();
        if headers.contains_key(shard) {
            continue;
        }
        let header = read_shard_header(&checkpoint.join(shard))?;
        for declared in header.tensors.keys().filter(|n| is_hc_name(n)) {
            match weight_map.get(declared) {
                Some(listed) if listed == shard => {}
                Some(listed) => {
                    return Err(error(format!("duplicate: {declared} is declared by both {shard} and {listed}")))
                }
                None => {
                    return Err(error(format!(
                        "{shard} declares {declared}, which the checkpoint index does not list"
                    )))
                }
            }
        }
        headers.insert(shard, header);
    }
    let mut weights = IhcWeights::zeroed(hc_dim);
    for slot in slots {
        let name = slot.name();
        let shard = weight_map[&name].as_str();
        let info = headers[shard]
            .tensors
            .get(&name)
            .ok_or_else(|| error(format!("{shard} does not declare {name}")))?;
        let shape = slot.shape(hc_dim);
        if info.dtype != Dtype::F32 || info.shape != shape {
            return Err(error(format!(
                "{name} is {} {:?}, expected F32 {shape:?}",
                info.dtype, info.shape
            )));
        }
        let bytes = read_tensor_bytes(&checkpoint.join(shard), &name)?;
        let out = weights.slot_mut(slot);
        if bytes.len() != out.len() * 4 {
            return Err(error(format!("{name} holds {} bytes, expected {}", bytes.len(), out.len() * 4)));
        }
        for (i, (value, word)) in out.iter_mut().zip(bytes.chunks_exact(4)).enumerate() {
            *value = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            if !value.is_finite() {
                return Err(error(format!("{name} holds a non-finite value ({value}) at element {i}")));
            }
        }
    }
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    /// The hc_fn row length of the synthetic checkpoints (the real one is `HC_DIM`).
    const DIM: usize = 16;
    const SHARDS: [&str; 2] = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"];

    /// A test directory under TMPDIR, removed when dropped.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Scratch {
            let dir = std::env::temp_dir().join(format!("hy4f-ihc-weights-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// One stored tensor of a synthetic checkpoint.
    struct Stored {
        name: String,
        dtype: &'static str,
        shape: Vec<u64>,
        data: Vec<u8>,
        shard: usize,
    }

    /// Element `i` of the `k`-th slot: exact in float32, distinct, of both signs.
    fn value(k: usize, i: usize) -> f32 {
        (k * 1024 + i) as f32 - 250_000.0
    }

    fn f32_bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
        values.into_iter().flat_map(f32::to_le_bytes).collect()
    }

    /// Every hc tensor, layers 0..40 in the first shard, the rest and the head in the second.
    fn tensors() -> Vec<Stored> {
        Slot::all()
            .into_iter()
            .enumerate()
            .map(|(k, slot)| {
                let shape = slot.shape(DIM);
                let count = shape.iter().product::<u64>() as usize;
                let shard = match slot {
                    Slot::Pre { layer, .. } if layer < 40 => 0,
                    _ => 1,
                };
                Stored { name: slot.name(), dtype: "F32", shape, data: f32_bytes((0..count).map(|i| value(k, i))), shard }
            })
            .collect()
    }

    fn find<'a>(tensors: &'a mut [Stored], name: &str) -> &'a mut Stored {
        tensors.iter_mut().find(|t| t.name == name).unwrap_or_else(|| panic!("{name} not in the fixture"))
    }

    /// Write the shards and an index that lists each name under the first shard holding it.
    fn write(dir: &Path, tensors: &[Stored]) {
        let mut map = serde_json::Map::new();
        let mut total = 0;
        for (s, file) in SHARDS.iter().enumerate() {
            let mut header = serde_json::Map::new();
            let mut data = Vec::new();
            for t in tensors.iter().filter(|t| t.shard == s) {
                let start = data.len();
                data.extend_from_slice(&t.data);
                header.insert(
                    t.name.clone(),
                    serde_json::json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [start, data.len()]}),
                );
                map.entry(t.name.clone()).or_insert(serde_json::json!(file));
            }
            let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
            let mut out = std::fs::File::create(dir.join(file)).unwrap();
            out.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            out.write_all(&header).unwrap();
            out.write_all(&data).unwrap();
            total += data.len();
        }
        let index = serde_json::json!({"metadata": {"total_size": total}, "weight_map": map});
        std::fs::write(dir.join("model.safetensors.index.json"), serde_json::to_vec(&index).unwrap()).unwrap();
    }

    /// Load the synthetic checkpoint `tensors`, or the refusal's message.
    fn try_load(tag: &str, tensors: &[Stored]) -> std::result::Result<IhcWeights, String> {
        let dir = Scratch::new(tag);
        write(&dir.0, tensors);
        load_rows(&dir.0, DIM).map_err(|e| e.to_string())
    }

    fn refusal(tag: &str, tensors: &[Stored]) -> String {
        match try_load(tag, tensors) {
            Ok(_) => panic!("{tag}: accepted"),
            Err(message) => {
                assert!(message.starts_with("ihc weights: "), "{tag}: {message}");
                message
            }
        }
    }

    #[test]
    fn every_set_is_read_as_stored_layer_major() {
        let weights = try_load("values", &tensors()).unwrap();
        assert_eq!(Slot::all().len(), TENSORS);
        assert_eq!(TENSORS, 255, "42 x 2 pre sets and the head, three tensors each");
        let mut k = 0;
        for layer in 0..LAYERS {
            for part in HcPart::ALL {
                let pre = weights.pre(layer, part).unwrap();
                for (field, values) in [(0, pre.hc_fn), (1, &pre.hc_base[..]), (2, &pre.hc_scale[..])] {
                    let want: Vec<u32> = (0..values.len()).map(|i| value(k + field, i).to_bits()).collect();
                    assert_eq!(values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want, "layer {layer} {part:?}");
                }
                assert_eq!(pre.hc_fn.len(), PRE_ROWS * DIM);
                // The layer-major arrays hold the same set at pre_set(layer, part).
                let set = pre_set(layer, part);
                assert_eq!(&weights.pre_fn_all()[set * PRE_ROWS * DIM..][..PRE_ROWS * DIM], pre.hc_fn);
                assert_eq!(&weights.pre_base_all()[set * PRE_ROWS..][..PRE_ROWS], pre.hc_base);
                assert_eq!(&weights.pre_scale_all()[set * PRE_SCALES..][..PRE_SCALES], pre.hc_scale);
                k += 3;
            }
        }
        let head = weights.head();
        assert_eq!(head.hc_fn.len(), HEAD_ROWS * DIM);
        for (field, values) in [(0, head.hc_fn), (1, &head.hc_base[..]), (2, &head.hc_scale[..])] {
            for (i, v) in values.iter().enumerate() {
                assert_eq!(v.to_bits(), value(k + field, i).to_bits(), "head field {field} element {i}");
            }
        }
        assert_eq!(weights.pre_fn_all().len(), PRE_SETS * PRE_ROWS * DIM);
        let message = weights.pre(LAYERS, HcPart::Attn).unwrap_err().to_string();
        assert!(message.contains("no pre set for layer 42"), "{message}");
    }

    #[test]
    fn another_dtype_or_shape_is_refused_by_name() {
        for (tag, name, dtype, shape, shown) in [
            ("shape-bf16", "model.layers.5.hc_attn_layer.hc_pre.hc_fn", "BF16", vec![8, 16], "is BF16 [8, 16], expected F32 [8, 16]"),
            ("shape-scale1", "model.layers.41.hc_mlp_layer.hc_pre.hc_scale", "F32", vec![1], "is F32 [1], expected F32 [2]"),
            ("shape-base2d", "model.layers.0.hc_attn_layer.hc_pre.hc_base", "F32", vec![1, 8], "is F32 [1, 8], expected F32 [8]"),
            ("shape-transposed", "model.hc_head.hc_head_fn", "F32", vec![16, 4], "is F32 [16, 4], expected F32 [4, 16]"),
            ("shape-f16", "model.hc_head.hc_head_scale", "F16", vec![1], "is F16 [1], expected F32 [1]"),
        ] {
            let mut all = tensors();
            let t = find(&mut all, name);
            let width = if dtype == "F32" { 4 } else { 2 };
            t.data = vec![0; shape.iter().product::<u64>() as usize * width];
            t.dtype = dtype;
            t.shape = shape;
            let message = refusal(tag, &all);
            assert!(message.contains(&format!("{name} {shown}")), "{tag}: {message}");
        }
    }

    #[test]
    fn a_non_finite_value_is_refused_by_name() {
        for (tag, name, at, bad) in [
            ("finite-nan", "model.layers.12.hc_mlp_layer.hc_pre.hc_fn", 37, f32::NAN),
            ("finite-inf", "model.hc_head.hc_head_base", 3, f32::INFINITY),
            ("finite-neginf", "model.layers.30.hc_attn_layer.hc_pre.hc_scale", 1, f32::NEG_INFINITY),
        ] {
            let mut all = tensors();
            find(&mut all, name).data[at * 4..at * 4 + 4].copy_from_slice(&bad.to_le_bytes());
            let message = refusal(tag, &all);
            assert!(message.contains(&format!("{name} holds a non-finite value")), "{tag}: {message}");
            assert!(message.contains(&format!("at element {at}")), "{tag}: {message}");
        }
    }

    #[test]
    fn a_missing_layer_or_head_tensor_is_refused_by_name() {
        let mut all = tensors();
        all.retain(|t| !t.name.starts_with("model.layers.40."));
        let message = refusal("missing-layer40", &all);
        assert!(
            message.contains("has no model.layers.40.hc_attn_layer.hc_pre.hc_fn (249 of 255 hc tensors listed)"),
            "{message}"
        );
        let mut all = tensors();
        all.retain(|t| t.name != "model.layers.41.hc_mlp_layer.hc_pre.hc_base");
        let message = refusal("missing-mlp41", &all);
        assert!(message.contains("has no model.layers.41.hc_mlp_layer.hc_pre.hc_base (254 of 255"), "{message}");
        let mut all = tensors();
        all.retain(|t| t.name != "model.hc_head.hc_head_scale");
        assert!(refusal("missing-head", &all).contains("has no model.hc_head.hc_head_scale"));
    }

    #[test]
    fn a_duplicate_is_refused_by_name() {
        // A second spelling of layer 7 in the index.
        let mut all = tensors();
        let copy = find(&mut all, "model.layers.7.hc_mlp_layer.hc_pre.hc_base");
        let twin = Stored { name: "model.layers.07.hc_mlp_layer.hc_pre.hc_base".into(), dtype: "F32", shape: copy.shape.clone(), data: copy.data.clone(), shard: 0 };
        all.push(twin);
        let message = refusal("duplicate-spelling", &all);
        assert!(
            message.contains(
                "duplicate: model.layers.07.hc_mlp_layer.hc_pre.hc_base and model.layers.7.hc_mlp_layer.hc_pre.hc_base both name"
            ),
            "{message}"
        );
        // A second shard declaring a tensor the index lists under the first.
        let mut all = tensors();
        let copy = find(&mut all, "model.layers.3.hc_attn_layer.hc_pre.hc_scale");
        let twin = Stored { name: copy.name.clone(), dtype: "F32", shape: copy.shape.clone(), data: copy.data.clone(), shard: 1 };
        all.push(twin);
        let message = refusal("duplicate-shards", &all);
        assert!(
            message.contains(&format!(
                "duplicate: model.layers.3.hc_attn_layer.hc_pre.hc_scale is declared by both {} and {}",
                SHARDS[1], SHARDS[0]
            )),
            "{message}"
        );
    }

    #[test]
    fn an_unknown_or_misspelled_hc_tensor_is_refused_by_name() {
        let extra = |name: &str| Stored { name: name.into(), dtype: "F32", shape: vec![2], data: f32_bytes([1.0, 2.0]), shard: 1 };
        for (tag, name, shown) in [
            ("unknown-layer42", "model.layers.42.hc_attn_layer.hc_pre.hc_scale", "of layer 42; the model has layers 0..41"),
            ("unknown-field", "model.layers.2.hc_attn_layer.hc_pre.hc_bias", "which is not an iHC tensor of this reader"),
            ("unknown-module", "model.layers.2.hc_ffn_layer.hc_pre.hc_fn", "which is not an iHC tensor of this reader"),
            ("unknown-suffix", "model.layers.2.hc_attn_layer.hc_pre.hc_fn.weight", "which is not an iHC tensor of this reader"),
            ("unknown-head", "model.hc_head.hc_head_bias", "which is not an iHC tensor of this reader"),
        ] {
            let mut all = tensors();
            all.push(extra(name));
            let message = refusal(tag, &all);
            assert!(message.contains(&format!("lists {name}, ")) && message.contains(shown), "{tag}: {message}");
        }
        // The only name of a slot, spelled with a leading zero.
        let mut all = tensors();
        find(&mut all, "model.layers.9.hc_attn_layer.hc_pre.hc_fn").name = "model.layers.09.hc_attn_layer.hc_pre.hc_fn".into();
        let message = refusal("unknown-zero", &all);
        assert!(
            message.contains("model.layers.09.hc_attn_layer.hc_pre.hc_fn is not the canonical spelling model.layers.9."),
            "{message}"
        );
        // A shard declaring an hc tensor the index does not list.
        let mut all = tensors();
        all.push(extra("model.layers.4.hc_attn_layer.hc_post.hc_scale"));
        let dir = Scratch::new("unknown-unindexed");
        write(&dir.0, &all);
        let mut index = load_index(&dir.0.join("model.safetensors.index.json")).unwrap().weight_map;
        index.remove("model.layers.4.hc_attn_layer.hc_post.hc_scale");
        let message = load_from(&dir.0, &index, DIM).unwrap_err().to_string();
        assert!(
            message.contains(&format!(
                "{} declares model.layers.4.hc_attn_layer.hc_post.hc_scale, which the checkpoint index does not list",
                SHARDS[1]
            )),
            "{message}"
        );
    }

    #[test]
    fn dfly_and_other_tensors_are_not_read() {
        let mut all = tensors();
        for name in ["model.dfly_layers.0.hc_attn_layer.hc_pre.hc_fn", "model.layers.3.self_attn.learnable_sink_param"] {
            all.push(Stored { name: name.into(), dtype: "BF16", shape: vec![1], data: vec![0; 2], shard: 0 });
        }
        assert_eq!(try_load("ignored-dfly", &all).unwrap(), try_load("ignored-plain", &tensors()).unwrap());
    }

    /// The official checkpoint, when IG_HY4F_WEIGHTS_DIR names it: reads only the hc tensors
    /// (about 117 MiB), checks the counts and shapes, and compares a few values with a separate
    /// minimal parse of their shards (the header's offsets, the raw little-endian floats).
    #[test]
    fn the_official_checkpoint_has_every_set_in_shape() {
        let Some(dir) = std::env::var_os("IG_HY4F_WEIGHTS_DIR") else {
            eprintln!("SKIP the_official_checkpoint_has_every_set_in_shape: IG_HY4F_WEIGHTS_DIR unset");
            return;
        };
        let dir = Path::new(&dir);
        let index = load_index(&dir.join("model.safetensors.index.json")).unwrap();
        let listed: Vec<&String> = index.weight_map.keys().filter(|n| is_hc_name(n)).collect();
        assert_eq!(listed.len(), TENSORS);
        let shards: std::collections::BTreeSet<&String> = listed.iter().map(|n| &index.weight_map[*n]).collect();
        let started = std::time::Instant::now();
        let weights = load(dir).unwrap();
        let seconds = started.elapsed().as_secs_f64();
        assert_eq!(weights.pre_fn_all().len(), PRE_SETS * PRE_ROWS * HC_DIM);
        assert_eq!(weights.pre_base_all().len(), PRE_SETS * PRE_ROWS);
        assert_eq!(weights.pre_scale_all().len(), PRE_SETS * PRE_SCALES);
        let mut sets = 0;
        for layer in 0..LAYERS {
            for part in HcPart::ALL {
                assert_eq!(weights.pre(layer, part).unwrap().hc_fn.len(), PRE_ROWS * HC_DIM);
                sets += 1;
            }
        }
        assert_eq!(sets, PRE_SETS);
        assert_eq!(weights.head().hc_fn.len(), HEAD_ROWS * HC_DIM);
        // Separate reads of single values: the first and last hc_fn element of two sets, and
        // the small tensors of the first and last set and of the head.
        use std::io::{Read, Seek, SeekFrom};
        let raw = |name: &str, element: u64, count: usize| -> Vec<f32> {
            let mut file = std::fs::File::open(dir.join(&index.weight_map[name])).unwrap();
            let mut word = [0u8; 8];
            file.read_exact(&mut word).unwrap();
            let n = u64::from_le_bytes(word);
            let mut text = vec![0u8; n as usize];
            file.read_exact(&mut text).unwrap();
            let header: serde_json::Value = serde_json::from_slice(&text).unwrap();
            assert_eq!(header[name]["dtype"], "F32", "{name}");
            let start = header[name]["data_offsets"][0].as_u64().unwrap();
            file.seek(SeekFrom::Start(8 + n + start + element * 4)).unwrap();
            let mut bytes = vec![0u8; count * 4];
            file.read_exact(&mut bytes).unwrap();
            bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let last = (PRE_ROWS * HC_DIM - 1) as u64;
        for (layer, part) in [(0, HcPart::Attn), (LAYERS - 1, HcPart::Mlp)] {
            let pre = weights.pre(layer, part).unwrap();
            let name = |field: &str| format!("model.layers.{layer}.{}.hc_pre.{field}", part.module());
            assert_eq!(bits(&raw(&name("hc_fn"), 0, 1)), bits(&pre.hc_fn[..1]));
            assert_eq!(bits(&raw(&name("hc_fn"), last, 1)), bits(&pre.hc_fn[last as usize..]));
            assert_eq!(bits(&raw(&name("hc_base"), 0, PRE_ROWS)), bits(pre.hc_base));
            assert_eq!(bits(&raw(&name("hc_scale"), 0, PRE_SCALES)), bits(pre.hc_scale));
        }
        let head = weights.head();
        assert_eq!(bits(&raw("model.hc_head.hc_head_base", 0, HEAD_ROWS)), bits(head.hc_base));
        assert_eq!(bits(&raw("model.hc_head.hc_head_scale", 0, HEAD_SCALES)), bits(head.hc_scale));
        let range = |v: &[f32]| v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)));
        let mib = (weights.pre_fn_all().len() + weights.pre_base_all().len() + weights.pre_scale_all().len()
            + head.hc_fn.len() + HEAD_ROWS + HEAD_SCALES) as f64
            * 4.0
            / (1 << 20) as f64;
        eprintln!(
            "ihc weights: {TENSORS} tensors ({PRE_SETS} pre sets + 1 head) from {} shards, {mib:.1} MiB in {seconds:.1} s; \
             pre hc_fn {:?}, hc_base {:?}, hc_scale {:?}; head hc_base {:?}, hc_scale {:?}",
            shards.len(),
            range(weights.pre_fn_all()),
            range(weights.pre_base_all()),
            range(weights.pre_scale_all()),
            head.hc_base,
            head.hc_scale
        );
    }
}
