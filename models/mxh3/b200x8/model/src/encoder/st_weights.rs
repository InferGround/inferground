//! Text-tower weights from the native safetensors checkpoint.
//!
//! # What this is
//!
//! The port reads the text tower under its own names: `embed_tokens.weight`,
//! `layers.N.self_attn.qkv_proj.weight`, `layers.N.mlp.gate_up_proj.weight`, ...
//! (`encoder::text::build_weights`). The native checkpoint spells the SAME tensors
//! under `model.language_model.*` and, for two of them, SPLIT:
//!
//! * `model.language_model.layers.N.self_attn.{q,k,v}_proj.weight` -> one
//!   `layers.N.self_attn.qkv_proj.weight`, whose rows upstream defines as
//!   `[q_all | k_all | v_all]` (`minimax_h3_encoder.cpp:144-150`, and its
//!   `LinearSlice` offsets `0 / q_width / q_width + kv_width`; twin
//!   `h3_ref_encoder.py:228 (text_forward)`);
//! * `model.language_model.layers.N.mlp.{gate,up}_proj.weight` -> one
//!   `layers.N.mlp.gate_up_proj.weight` with rows `[gate | up]`
//!   (`minimax_h3_encoder.cpp:211-217`; twin `:266`).
//!
//! Every other name is the prefix shim ([`native_name`]) only.
//!
//! # The plan comes from the port, not from a second table
//!
//! [`text_tower_plan`] derives the expected slot names and shapes from the
//! [`TextConfig`] and `encoder::text::declared_slots` -- the SAME table
//! `build_weights` fills -- so the plan cannot drift from the forward pass. Every
//! failure is BY NAME: a missing tensor, an unexpected shape, a non-float dtype, or
//! a concatenation that does not reproduce the port's declared shape.
//!
//! The vision tower is deliberately NOT part of this plan: t2va does not need it,
//! and a tensor outside the language-model prefix is never requested.

use crate::encoder::text::{declared_shape, declared_slots, TextConfig, WeightBag};
use crate::parallel;
use crate::safetensors::{bf16_to_f32, StDtype};
use crate::safetensors_sharded::ShardedStore;

/// The native checkpoint's prefix for the language tower.
pub const NATIVE_TEXT_PREFIX: &str = "model.language_model.";

/// The eight tensor suffixes a text layer carries, and how they map onto the
/// port's eight slots. The slice syntax is `[q | k | v]` / `[gate | up]` in the
/// order the upstream reference slices them.
///
/// `(port suffix, native suffixes in fold order)`.
pub const TEXT_SLOT_RULES: [(&str, &[&str]); 8] = [
    ("input_layernorm.weight", &["input_layernorm.weight"]),
    ("self_attn.q_norm.weight", &["self_attn.q_norm.weight"]),
    ("self_attn.k_norm.weight", &["self_attn.k_norm.weight"]),
    (
        "self_attn.qkv_proj.weight",
        &[
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
        ],
    ),
    ("self_attn.o_proj.weight", &["self_attn.o_proj.weight"]),
    (
        "post_attention_layernorm.weight",
        &["post_attention_layernorm.weight"],
    ),
    (
        "mlp.gate_up_proj.weight",
        &["mlp.gate_proj.weight", "mlp.up_proj.weight"],
    ),
    ("mlp.down_proj.weight", &["mlp.down_proj.weight"]),
];

/// The text tower's geometry, derived from the port's config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextGeometry {
    /// `embed_tokens` rows (the stored hidden width).
    pub hidden: usize,
    /// `embed_tokens` columns.
    pub vocab: usize,
    /// The number of `layers.N.` blocks this plan assembles.
    pub layers: usize,
    /// `mlp.gate_proj` output width.
    pub intermediate: usize,
    /// `self_attn.q_norm` width (the per-head dimension).
    pub head_dim: usize,
    /// `q_width / head_dim`.
    pub heads: usize,
    /// `kv_width / head_dim`.
    pub kv_heads: usize,
}

impl TextGeometry {
    /// The fused qkv's q width.
    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// The fused qkv's k/v width.
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

/// The native checkpoint's spelling of a port slot.
///
/// `embed_tokens.weight` and `layers.N.*` are the only language-tower slots the port
/// reads; anything else (a vision-tower name, say) is `None` rather than a silent
/// prefix, so a caller cannot address a tensor this plan does not own.
pub fn native_name(port_name: &str) -> Option<String> {
    if port_name == "embed_tokens.weight" || port_name.starts_with("layers.") {
        Some(format!("{NATIVE_TEXT_PREFIX}{port_name}"))
    } else {
        None
    }
}

/// One native tensor feeding a port slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanPart {
    /// The native checkpoint's own name.
    pub name: String,
    /// The torch shape this part must carry.
    pub shape: Vec<usize>,
}

/// One port slot and the native tensors that feed it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanSlot {
    /// The port's own name (`layers.3.self_attn.qkv_proj.weight`).
    pub port_name: String,
    /// The contributing native tensors, in fold order.
    pub parts: Vec<PlanPart>,
    /// The port's declared shape for this slot.
    pub port_shape: Vec<usize>,
}

/// The whole text tower's plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextTowerPlan {
    /// The geometry derived from the port's config.
    pub geometry: TextGeometry,
    /// Every slot, in port order (`embed_tokens` first, then layer by layer).
    pub slots: Vec<PlanSlot>,
    /// The native tensors this plan consumes.
    pub consumed: usize,
}

/// The port's declared shape for a slot, or `None` when the port has no such slot.
fn port_shape(config: &TextConfig, port_name: &str) -> Option<Vec<usize>> {
    declared_shape(config, port_name).map(|shape| shape.iter().map(|d| *d as usize).collect())
}

/// The native part shapes for one port slot.
fn part_shapes(
    config: &TextConfig,
    geometry: &TextGeometry,
    port_name: &str,
    parts: &[&str],
) -> Result<Vec<Vec<usize>>, String> {
    let hidden = geometry.hidden;
    let shapes: Vec<Vec<usize>> = match parts {
        ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"] => {
            vec![
                vec![geometry.q_width(), hidden],
                vec![geometry.kv_width(), hidden],
                vec![geometry.kv_width(), hidden],
            ]
        }
        ["mlp.gate_proj.weight", "mlp.up_proj.weight"] => vec![
            vec![geometry.intermediate, hidden],
            vec![geometry.intermediate, hidden],
        ],
        _ => {
            let shape = port_shape(config, port_name).ok_or_else(|| {
                format!("encoder text plan: the port declares no slot {port_name}")
            })?;
            vec![shape]
        }
    };
    if shapes.len() != parts.len() {
        return Err(format!(
            "encoder text plan: {port_name} maps {} part(s) onto {} shape(s)",
            parts.len(),
            shapes.len()
        ));
    }
    Ok(shapes)
}

/// Derive the geometry from the port's config.
fn geometry_from_config(config: &TextConfig) -> TextGeometry {
    TextGeometry {
        hidden: config.hidden.max(0) as usize,
        vocab: config.vocab.max(0) as usize,
        layers: config.config_layers.max(0) as usize,
        intermediate: config.intermediate.max(0) as usize,
        head_dim: config.head_dim.max(0) as usize,
        heads: config.heads.max(0) as usize,
        kv_heads: config.kv_heads.max(0) as usize,
    }
}

/// Build the text tower's load plan from the port's own declarations.
///
/// Every failure is BY NAME: an unfed port slot or a shape disagreement names the
/// slot it is about.
pub fn text_tower_plan(config: &TextConfig) -> Result<TextTowerPlan, String> {
    let geometry = geometry_from_config(config);
    let mut slots = Vec::new();
    push_slot(
        &mut slots,
        config,
        &geometry,
        "embed_tokens.weight",
        &["embed_tokens.weight"],
    )?;
    for layer in 0..geometry.layers {
        for (port_suffix, native_suffixes) in TEXT_SLOT_RULES {
            let port_name = format!("layers.{layer}.{port_suffix}");
            push_slot(&mut slots, config, &geometry, &port_name, native_suffixes)?;
        }
    }
    Ok(TextTowerPlan {
        geometry,
        consumed: slots.iter().map(|slot| slot.parts.len()).sum(),
        slots,
    })
}

fn push_slot(
    slots: &mut Vec<PlanSlot>,
    config: &TextConfig,
    geometry: &TextGeometry,
    port_name: &str,
    native_suffixes: &[&str],
) -> Result<(), String> {
    let declared = port_shape(config, port_name)
        .ok_or_else(|| format!("encoder text plan: the port declares no slot {port_name}"))?;
    let shapes = part_shapes(config, geometry, port_name, native_suffixes)?;
    let mut planned: Option<Vec<usize>> = None;
    let mut parts = Vec::new();
    for (suffix, shape) in native_suffixes.iter().zip(shapes) {
        let name = if port_name == "embed_tokens.weight" {
            native_name(port_name)
                .ok_or_else(|| format!("encoder text plan: {port_name} has no native name"))?
        } else {
            let layer = port_name
                .strip_prefix("layers.")
                .and_then(|rest| rest.split_once('.'))
                .map(|(layer, _)| layer)
                .ok_or_else(|| format!("encoder text plan: {port_name} is not a layer slot"))?;
            format!("{NATIVE_TEXT_PREFIX}layers.{layer}.{suffix}")
        };
        if shape.len() != declared.len() {
            return Err(format!(
                "encoder text plan: {port_name} mixes {}-D and {}-D parts",
                declared.len(),
                shape.len()
            ));
        }
        match &planned {
            None => planned = Some(shape.clone()),
            Some(current) => {
                let mut merged = current.clone();
                merged[0] += shape[0];
                for index in 1..merged.len() {
                    if merged[index] != shape[index] {
                        return Err(format!(
                            "encoder text plan: {port_name} parts disagree on dim {index}: \
                             {merged:?} vs {shape:?} ({name})"
                        ));
                    }
                }
                planned = Some(merged);
            }
        }
        parts.push(PlanPart { name, shape });
    }
    let planned = planned.ok_or_else(|| format!("encoder text plan: {port_name} has no parts"))?;
    if planned != declared {
        return Err(format!(
            "encoder text plan: {port_name} plans {planned:?} but the port declares {declared:?}"
        ));
    }
    slots.push(PlanSlot {
        port_name: port_name.to_string(),
        parts,
        port_shape: declared,
    });
    Ok(())
}

/// Check a loaded bag against the text tower's OWN slot declarations.
///
/// `declared_slots` is the table `build_weights` fills, so this is the contract the
/// forward pass relies on: a missing slot, or one whose shape differs from what the
/// port declares for `config`, is refused BY NAME rather than left to fault later.
pub fn check_text_bag_against(bag: &WeightBag, config: &TextConfig) -> Result<(), String> {
    for (name, shape, _) in declared_slots(config) {
        if !bag.contains(&name) {
            return Err(format!(
                "encoder text weights: the checkpoint carries no {name}, which the text tower reads"
            ));
        }
        let got = bag.shape(&name).to_vec();
        if got != shape {
            return Err(format!(
                "encoder text weights: {name} is {got:?} but the text tower declares {shape:?}"
            ));
        }
    }
    Ok(())
}

/// Assemble ONE plan slot from the native shard set: materialise every part, hold it
/// to the plan, and concatenate along dim 0 in the plan's fold order.
fn assemble_slot(store: &ShardedStore, slot: &PlanSlot) -> Result<(Vec<i64>, Vec<f32>), String> {
    let mut values: Vec<f32> = Vec::new();
    let mut rows = 0usize;
    let mut width: Option<usize> = None;
    for part in &slot.parts {
        let tensor = store.read(&part.name)?;
        if tensor.shape != part.shape {
            return Err(format!(
                "encoder text weights: {} is stored as {:?} but the plan declares {:?} \
                 (needed for {})",
                part.name, tensor.shape, part.shape, slot.port_name
            ));
        }
        let decoded: Vec<f32> = match tensor.dtype {
            StDtype::F32 => tensor
                .bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            StDtype::BF16 => tensor
                .bytes
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => {
                return Err(format!(
                    "encoder text weights: {} is stored as {other:?}; the native checkpoint is \
                     F32/BF16 only",
                    part.name
                ))
            }
        };
        match width {
            None => width = tensor.shape.last().copied(),
            Some(existing) => {
                if tensor.shape.last().copied() != Some(existing) {
                    return Err(format!(
                        "encoder text weights: {} cannot concatenate into {} \
                         (row width {:?} vs {existing:?})",
                        part.name,
                        slot.port_name,
                        tensor.shape.last()
                    ));
                }
            }
        }
        rows += tensor.shape.first().copied().unwrap_or(0);
        values.extend_from_slice(&decoded);
    }
    let declared = slot
        .port_shape
        .iter()
        .map(|d| *d as i64)
        .collect::<Vec<i64>>();
    if values.len() as i64 != declared.iter().product::<i64>() {
        return Err(format!(
            "encoder text weights: {} assembled {} value(s), the port declares {declared:?}",
            slot.port_name,
            values.len()
        ));
    }
    if rows != slot.port_shape[0] {
        return Err(format!(
            "encoder text weights: {} assembled {rows} row(s), the port declares {}",
            slot.port_name, slot.port_shape[0]
        ));
    }
    Ok((declared, values))
}

/// Build the text tower's [`WeightBag`] from the NATIVE checkpoint's shard set.
///
/// The plan comes from `config`, so the geometry the loader reads is exactly the
/// geometry the forward pass declares. A slot is assembled only from its own `parts`
/// -- no slot reads another's bytes and no reduction spans slots -- so the slots can
/// be materialised on separate cores and reassembled in the plan's own order, which
/// makes the bag byte-identical to the serial one. This is the single largest host
/// stage of the checkpoint load (the shipped text tower is ~100 GB in f32 at 64
/// layers); see `crate::parallel`.
pub fn text_weights_from_safetensors(
    store: &ShardedStore,
    config: &TextConfig,
) -> Result<WeightBag, String> {
    let plan = text_tower_plan(config)?;
    let slots = parallel::map_indexed(plan.slots.len(), |index| {
        let slot = &plan.slots[index];
        assemble_slot(store, slot)
            .map(|(declared, values)| (slot.port_name.clone(), declared, values))
    })
    .into_iter()
    .collect::<Result<Vec<_>, String>>()?;
    let bag = WeightBag::from_slots(slots);
    check_text_bag_against(&bag, config)?;
    Ok(bag)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shipped geometry the port assembles: 50 of the checkpoint's 64 layers.
    fn shipped_config() -> TextConfig {
        let mut config = crate::encoder::text::text_tower_shipped(1);
        // H3 keeps `selected_layer` = 50 layers (the vendored C++ budget); the
        // checkpoint carries all 64. The loader assembles what the tower runs.
        config.config_layers = config.selected_layer;
        config
    }

    /// The plan builds, consumes the tower's 551 tensors and feeds the port's
    /// slots at the shipped geometry.
    #[test]
    fn plan_feeds_every_port_slot_from_every_text_tensor() {
        let plan = text_tower_plan(&shipped_config()).expect("plan");
        assert_eq!(plan.geometry.layers, 50);
        assert_eq!(plan.geometry.hidden, 5120);
        assert_eq!(plan.geometry.vocab, 151_936);
        assert_eq!(plan.geometry.intermediate, 25_600);
        assert_eq!(plan.geometry.head_dim, 128);
        assert_eq!(plan.geometry.heads, 64);
        assert_eq!(plan.geometry.kv_heads, 8);
        // 50 layers x 8 slots + embed_tokens.
        assert_eq!(plan.slots.len(), 50 * 8 + 1);
        // 50 layers x 11 tensors + embed_tokens.
        assert_eq!(plan.consumed, 551);
        for slot in &plan.slots {
            assert!(!slot.parts.is_empty(), "{}", slot.port_name);
            let mut planned = vec![0usize; slot.port_shape.len()];
            for part in &slot.parts {
                planned[0] += part.shape[0];
            }
            assert_eq!(planned[0], slot.port_shape[0], "{}", slot.port_name);
        }
    }

    /// The two folds are the upstream row orders, and their widths add up.
    #[test]
    fn folds_follow_the_upstream_row_order() {
        let plan = text_tower_plan(&shipped_config()).expect("plan");
        let slot = |name: &str| {
            plan.slots
                .iter()
                .find(|slot| slot.port_name == name)
                .unwrap_or_else(|| panic!("no slot {name}"))
        };
        let qkv = slot("layers.0.self_attn.qkv_proj.weight");
        let parts: Vec<&str> = qkv.parts.iter().map(|part| part.name.as_str()).collect();
        assert_eq!(
            parts,
            vec![
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.language_model.layers.0.self_attn.k_proj.weight",
                "model.language_model.layers.0.self_attn.v_proj.weight",
            ]
        );
        // 8192 q rows + 1024 k rows + 1024 v rows (heads 64 / kv_heads 8,
        // head_dim 128, hidden 5120).
        assert_eq!(qkv.port_shape, vec![10_240, 5120]);
        let gate_up = slot("layers.0.mlp.gate_up_proj.weight");
        let parts: Vec<&str> = gate_up
            .parts
            .iter()
            .map(|part| part.name.as_str())
            .collect();
        assert_eq!(
            parts,
            vec![
                "model.language_model.layers.0.mlp.gate_proj.weight",
                "model.language_model.layers.0.mlp.up_proj.weight",
            ]
        );
        assert_eq!(gate_up.port_shape, vec![51_200, 5120]);
    }

    /// The shim maps exactly the two language-tower spellings and refuses the rest.
    #[test]
    fn the_name_shim_maps_only_the_language_model() {
        assert_eq!(
            native_name("embed_tokens.weight").as_deref(),
            Some("model.language_model.embed_tokens.weight")
        );
        assert_eq!(
            native_name("layers.0.self_attn.q_proj.weight").as_deref(),
            Some("model.language_model.layers.0.self_attn.q_proj.weight")
        );
        assert_eq!(native_name("visual.blocks.0.attn.qkv.weight"), None);
        assert_eq!(native_name("lm_head.weight"), None);
    }

    // -----------------------------------------------------------------------------------
    // The synthetic native shard set
    // -----------------------------------------------------------------------------------

    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT: AtomicUsize = AtomicUsize::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let at = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("mxh3-st-enc-{}-{at}-{tag}", std::process::id()));
            fs::create_dir_all(&path).expect("temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn reduced_config() -> TextConfig {
        TextConfig {
            seq: 1,
            config_layers: 2,
            selected_layer: 2,
            ..crate::encoder::text::TEXT_TOWER
        }
    }

    /// The fixture's value formula: name- and index-derived, so a wrong name or a
    /// wrong fold order cannot pass.
    fn tensor_value(name: &str, index: usize) -> f32 {
        let bias = name.bytes().map(|b| b as u32).sum::<u32>() % 13;
        ((index * 7) % 251) as f32 * 0.25 - bias as f32
    }

    /// Write the plan's native tensors as one F32 shard plus its index.
    fn write_store(dir: &Path, config: &TextConfig, mutation: Option<&str>) {
        let plan = text_tower_plan(config).expect("plan");
        let mut entries = Vec::new();
        let mut map = Vec::new();
        let mut payload: Vec<u8> = Vec::new();
        for slot in &plan.slots {
            for part in &slot.parts {
                if mutation == Some("missing")
                    && part.name.ends_with("layers.0.self_attn.v_proj.weight")
                {
                    continue;
                }
                let mut shape = part.shape.clone();
                if mutation == Some("bad-shape")
                    && part.name.ends_with("layers.0.self_attn.q_proj.weight")
                {
                    // One row short: the plan's shape check must refuse it BY NAME.
                    shape[0] -= 1;
                }
                let count: usize = shape.iter().product();
                let begin = payload.len();
                for index in 0..count {
                    payload.extend_from_slice(&tensor_value(&part.name, index).to_le_bytes());
                }
                let end = payload.len();
                let dims = shape
                    .iter()
                    .map(|dim| dim.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                entries.push(format!(
                    "\"{}\":{{\"dtype\":\"F32\",\"shape\":[{dims}],\"data_offsets\":[{begin},{end}]}}",
                    part.name
                ));
                map.push(format!("\"{}\":\"shard.safetensors\"", part.name));
            }
        }
        let header = format!("{{{}}}", entries.join(","));
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(&payload);
        fs::write(dir.join("shard.safetensors"), file).expect("write shard");
        fs::write(
            dir.join(crate::safetensors_sharded::INDEX_FILE),
            format!("{{\"weight_map\":{{{}}}}}", map.join(",")),
        )
        .expect("write index");
    }

    /// The loader turns the native shard set into the port's `WeightBag`, and every
    /// value is the fixture's own concatenation -- checked OUTSIDE the loader.
    #[test]
    fn the_loader_assembles_the_reduced_tower_from_native_shards() {
        let config = reduced_config();
        let dir = TempDir::new("load");
        write_store(dir.path(), &config, None);
        let store = ShardedStore::open(dir.path()).expect("open store");
        let bag = text_weights_from_safetensors(&store, &config).expect("load");

        let declared = declared_slots(&config);
        assert_eq!(bag.keys().len(), declared.len());
        let plan = text_tower_plan(&config).expect("plan");
        for slot in &plan.slots {
            let shape: Vec<i64> = bag.shape(&slot.port_name).to_vec();
            assert_eq!(
                shape,
                slot.port_shape
                    .iter()
                    .map(|d| *d as i64)
                    .collect::<Vec<i64>>(),
                "{}",
                slot.port_name
            );
            let mut expected: Vec<f32> = Vec::new();
            for part in &slot.parts {
                let count: usize = part.shape.iter().product();
                expected.extend((0..count).map(|index| tensor_value(&part.name, index)));
            }
            assert_eq!(
                bag.get(&slot.port_name),
                expected.as_slice(),
                "{}",
                slot.port_name
            );
        }
        // ... and the qkv fold really is [q | k | v] at the port's row widths.
        let q_width = config.q_width() as usize;
        let kv_width = config.kv_width() as usize;
        let hidden = config.hidden as usize;
        let qkv = bag.get("layers.0.self_attn.qkv_proj.weight");
        let q_name = "model.language_model.layers.0.self_attn.q_proj.weight";
        let k_name = "model.language_model.layers.0.self_attn.k_proj.weight";
        let v_name = "model.language_model.layers.0.self_attn.v_proj.weight";
        let read = |name: &str| -> Vec<f32> {
            let tensor = store.read(name).expect("part");
            tensor
                .bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        assert_eq!(&qkv[..q_width * hidden], &read(q_name)[..]);
        assert_eq!(
            &qkv[q_width * hidden..(q_width + kv_width) * hidden],
            &read(k_name)[..]
        );
        assert_eq!(&qkv[(q_width + kv_width) * hidden..], &read(v_name)[..]);
    }

    /// Malformed shard sets are refused BY NAME.
    #[test]
    fn malformed_shards_are_refused_by_name() {
        let config = reduced_config();
        let dir = TempDir::new("missing");
        write_store(dir.path(), &config, Some("missing"));
        let store = ShardedStore::open(dir.path()).expect("open store");
        let error = match text_weights_from_safetensors(&store, &config) {
            Ok(_) => panic!("a missing tensor must be refused"),
            Err(error) => error,
        };
        assert!(error.contains("v_proj"), "{error}");

        let dir = TempDir::new("bad-shape");
        write_store(dir.path(), &config, Some("bad-shape"));
        let store = ShardedStore::open(dir.path()).expect("open store");
        let error = match text_weights_from_safetensors(&store, &config) {
            Ok(_) => panic!("a short tensor must be refused"),
            Err(error) => error,
        };
        assert!(error.contains("q_proj"), "{error}");
    }

    /// A config the shard set does not satisfy is refused by name instead of faulting
    /// later in the forward pass.
    #[test]
    fn a_config_the_checkpoint_does_not_satisfy_is_refused_by_name() {
        let config = reduced_config();
        let dir = TempDir::new("config");
        write_store(dir.path(), &config, None);
        let store = ShardedStore::open(dir.path()).expect("open store");
        let bag = text_weights_from_safetensors(&store, &config).expect("load");
        check_text_bag_against(&bag, &config).expect("the fixture satisfies its own config");
        let mut other = config;
        other.hidden = 128;
        let error = match check_text_bag_against(&bag, &other) {
            Ok(()) => panic!("a mismatched config must be refused"),
            Err(error) => error,
        };
        assert!(error.contains("embed_tokens"), "{error}");
    }
}
