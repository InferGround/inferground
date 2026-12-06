//! Pro-only, tensor-at-a-time safetensors loading.
//!
//! The mapping/owner boundary follows the pinned vLLM V4 loader. The byte
//! layouts reuse native_layout unchanged: no converted file, Q8 requant or numeric
//! conversion of UE8M0 exponent bytes occurs here.

use super::safetensors::{self, Dtype};
use super::{
    load_safetensors_dir, pack_ue8m0_mn_major, packed_sf_bytes, DeviceBuf, NativeCheckpoint, NativeExpertArena,
    NativeFp8Layout, NativeMxfp4Layout, Result,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::collections::HashSet;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

pub const PRO_LAYERS: usize = 61;
/// R2 D: the checkpoint's NextN (MTP) block `mtp.0.*`, addressed as layer 61 when
/// `IG_PRO_NEXTN=1`. It has no compressor (SWA-only attention, ratio 0).
pub const PRO_NEXTN_LAYER: usize = 61;

pub fn nextn_enabled() -> bool {
    std::env::var("IG_PRO_NEXTN").as_deref() == Ok("1")
}

/// Tensor-name prefix of a main layer (`layers.N.`) or of the NextN block (`mtp.0.`).
/// `true` for a tensor of a main layer or of the NextN block.
pub fn is_layer_tensor(name: &str) -> bool {
    name.starts_with("layers.") || name.starts_with("mtp.0.")
}

/// Compression ratio of a main layer, or 0 for the NextN block (pure SWA).
pub fn layer_compress_ratio(config: &ProConfig, layer: usize) -> Option<u32> {
    if layer == PRO_NEXTN_LAYER {
        Some(0)
    } else {
        config.compress_ratios.get(layer).copied()
    }
}

pub fn layer_prefix(layer: usize) -> String {
    if layer == PRO_NEXTN_LAYER {
        "mtp.0.".to_string()
    } else {
        format!("layers.{layer}.")
    }
}
pub const PRO_EXPERTS: usize = 384;
pub const PRO_WORLD: usize = 8;
pub const PRO_LOCAL_EXPERTS: usize = 48;

pub(super) const PRO_WQKV_Q: usize = 1536;
pub(super) const PRO_WQKV_KV: usize = 512;
pub(super) const PRO_WQKV_ROWS: usize = PRO_WQKV_Q + PRO_WQKV_KV;
pub(super) const PRO_WQKV_HIDDEN: usize = 7168;


/// The supported official Pro geometry, retained with its complete config.
#[derive(Debug, Clone, Serialize)]
pub struct ProConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub q_rank: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_intermediate: usize,
    pub index_top_k: usize,
    pub compress_ratios: Vec<u32>,
    pub raw: Value,
}

impl ProConfig {
    pub fn from_json(raw: Value) -> Result<Self> {
        if raw["model_type"] != "deepseek_v4"
            || raw["architectures"] != serde_json::json!(["DeepseekV4ForCausalLM"])
        {
            return Err("Pro loader requires DeepseekV4ForCausalLM".into());
        }
        for (key, expected) in [
            ("hidden_size", 7168),
            ("num_hidden_layers", 61),
            ("n_routed_experts", 384),
            ("num_experts_per_tok", 6),
            ("num_attention_heads", 128),
            ("num_key_value_heads", 1),
            ("head_dim", 512),
            ("q_lora_rank", 1536),
            ("o_lora_rank", 1024),
            ("o_groups", 16),
            ("moe_intermediate_size", 3072),
            ("index_head_dim", 128),
            ("index_n_heads", 64),
            ("index_topk", 1024),
            ("num_hash_layers", 3),
            ("n_shared_experts", 1),
            ("hc_mult", 4),
            ("sliding_window", 128),
            ("vocab_size", 129280),
        ] {
            if raw[key].as_u64() != Some(expected) {
                return Err(format!(
                    "Pro geometry mismatch: {key}={}, expected {expected}",
                    raw[key]
                )
                .into());
            }
        }
        if raw["expert_dtype"] != "fp4" || raw["torch_dtype"] != "bfloat16" {
            return Err("Pro loader requires official FP4 experts and BF16 model dtype".into());
        }
        let quant = &raw["quantization_config"];
        if quant["fmt"] != "e4m3"
            || quant["quant_method"] != "fp8"
            || quant["scale_fmt"] != "ue8m0"
            || quant["weight_block_size"] != serde_json::json!([128, 128])
        {
            return Err("Pro loader requires FP8 E4M3 block-128 with UE8M0 scales".into());
        }
        let ratios = raw["compress_ratios"]
            .as_array()
            .ok_or("Pro compress_ratios must be an array")?;
        if ratios.len() < PRO_LAYERS {
            return Err("Pro compress_ratios does not cover 61 layers".into());
        }
        let mut compress_ratios = Vec::with_capacity(PRO_LAYERS);
        for value in ratios.iter().take(PRO_LAYERS) {
            let ratio = value
                .as_u64()
                .ok_or("Pro compression ratio is not an integer")?;
            if !matches!(ratio, 0 | 4 | 128) {
                return Err(format!("unsupported Pro compression ratio {ratio}").into());
            }
            compress_ratios.push(ratio as u32);
        }
        Ok(Self {
            hidden: 7168,
            layers: PRO_LAYERS,
            heads: 128,
            q_rank: 1536,
            experts: PRO_EXPERTS,
            top_k: 6,
            expert_intermediate: 3072,
            index_top_k: 1024,
            compress_ratios,
            raw,
        })
    }
}

/// DP8/EP8 ownership; no implicit rank-zero or different-world fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ProRank {
    rank: usize,
}

impl ProRank {
    pub fn new(rank: usize, world: usize) -> Result<Self> {
        if world != PRO_WORLD || rank >= PRO_WORLD {
            return Err(
                format!("Pro requires rank in 0..8 and DP8+EP8, got {rank}/{world}").into(),
            );
        }
        Ok(Self { rank })
    }
    pub fn rank(self) -> usize {
        self.rank
    }
    pub fn first_expert(self) -> usize {
        self.rank * PRO_LOCAL_EXPERTS
    }
    pub fn end_expert(self) -> usize {
        self.first_expert() + PRO_LOCAL_EXPERTS
    }
    pub fn owns(self, expert: usize) -> bool {
        (self.first_expert()..self.end_expert()).contains(&expert)
    }
}

/// R3 expert placement (`IG_PRO_R3_EXPERT_PLACEMENT` = JSON path, `IG_PRO_R3_EXPERT_PLACEMENT_SHA256`):
/// per MoE layer (61 main layers and NextN), the physical id of every logical expert; the
/// physical expert `p` lives on rank `p / 48` at local slot `p % 48`, which is where the MegaMoE
/// operator expects it, so the router's logical ids are remapped before dispatch. Without the
/// variable every layer keeps the checkpoint order (rank `r` owns `48 r .. 48 r + 48`).
pub struct ProExpertPlacement {
    physical: Vec<Vec<u16>>,
}

impl ProExpertPlacement {
    pub const LAYERS: usize = PRO_NEXTN_LAYER + 1;

    fn parse(bytes: &[u8]) -> Result<Self> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct File {
            schema: u32,
            experts: usize,
            local: usize,
            physical: Vec<Vec<u16>>,
            #[serde(default)]
            note: Option<String>,
        }
        let file: File = serde_json::from_slice(bytes)?;
        let _ = file.note;
        if file.schema != 1 || file.experts != PRO_EXPERTS || file.local != PRO_LOCAL_EXPERTS
            || file.physical.len() != Self::LAYERS
        {
            return Err("R3 expert placement geometry differs from the Pro checkpoint".into());
        }
        for (layer, row) in file.physical.iter().enumerate() {
            let mut seen = vec![false; PRO_EXPERTS];
            if row.len() != PRO_EXPERTS
                || row.iter().any(|&p| (p as usize) >= PRO_EXPERTS || std::mem::replace(&mut seen[p as usize], true))
            {
                return Err(format!("R3 expert placement layer {layer} is not a permutation").into());
            }
        }
        Ok(Self { physical: file.physical })
    }

    /// `rows()[layer][logical] = physical`.
    pub fn rows(&self) -> &[Vec<u16>] {
        &self.physical
    }

    /// Logical experts of `rank` in `layer`, in local slot order.
    pub fn rank_experts(&self, rank: ProRank, layer: usize) -> Vec<usize> {
        let mut experts = vec![0; PRO_LOCAL_EXPERTS];
        for (logical, &physical) in self.physical[layer].iter().enumerate() {
            if physical as usize / PRO_LOCAL_EXPERTS == rank.rank() {
                experts[physical as usize % PRO_LOCAL_EXPERTS] = logical;
            }
        }
        experts
    }

    /// `ROUTE_LAYERS` x 384 I32 remap table (`table[layer][logical] = physical`); layers past
    /// NextN keep the identity.
    pub fn remap_table(&self, layers: usize) -> Vec<i32> {
        let mut table: Vec<i32> = (0..layers * PRO_EXPERTS).map(|i| (i % PRO_EXPERTS) as i32).collect();
        for (layer, row) in self.physical.iter().enumerate().take(layers) {
            for (logical, &physical) in row.iter().enumerate() {
                table[layer * PRO_EXPERTS + logical] = physical as i32;
            }
        }
        table
    }
}

/// The configured placement, read and verified once per process.
pub fn r3_expert_placement() -> Result<Option<&'static ProExpertPlacement>> {
    static PLACEMENT: std::sync::OnceLock<std::result::Result<Option<ProExpertPlacement>, String>> =
        std::sync::OnceLock::new();
    let loaded = PLACEMENT.get_or_init(|| {
        let Some(path) = std::env::var_os("IG_PRO_R3_EXPERT_PLACEMENT") else { return Ok(None) };
        let expected = std::env::var("IG_PRO_R3_EXPERT_PLACEMENT_SHA256").unwrap_or_default();
        let bytes = std::fs::read(&path).map_err(|e| format!("R3 expert placement read: {e}"))?;
        if sha256_hex(&bytes) != expected {
            return Err("R3 expert placement differs from IG_PRO_R3_EXPERT_PLACEMENT_SHA256".into());
        }
        ProExpertPlacement::parse(&bytes).map(Some).map_err(|e| e.to_string())
    });
    match loaded {
        Ok(placement) => Ok(placement.as_ref()),
        Err(error) => Err(error.clone().into()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ProTensorFormat {
    Bf16,
    F32,
    I64,
    Fp8E4m3Block128,
    Mxfp4Block32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProTensorSpec {
    pub name: String,
    pub shape: Vec<u64>,
    pub format: ProTensorFormat,
    pub source_bytes: u64,
    pub device_bytes: u64,
    pub layer: Option<usize>,
    pub expert: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProLoadPlan {
    pub rank: ProRank,
    pub tensors: Vec<ProTensorSpec>,
    pub source_bytes: u64,
    pub device_bytes: u64,
    pub mtp_loaded: bool,
}

/// Owns actual open shard files. A plan never creates a model data cache.
pub struct ProCheckpoint {
    pub config: ProConfig,
    root: PathBuf,
    checkpoint: NativeCheckpoint,
    /// R2 D: `mtp.0.*` is validated, planned and loadable as layer 61.
    pub nextn: bool,
}

fn tensor_layer(name: &str) -> Result<Option<usize>> {
    if let Some(tail) = name.strip_prefix("mtp.") {
        return if tail.starts_with("0.") {
            Ok(Some(PRO_NEXTN_LAYER))
        } else {
            Err(format!("Pro NextN block out of range: {name}").into())
        };
    }
    if let Some(tail) = name.strip_prefix("layers.") {
        let layer = tail
            .split('.')
            .next()
            .ok_or("missing layer index")?
            .parse::<usize>()
            .map_err(|_| "invalid layer index")?;
        if layer >= PRO_LAYERS {
            return Err(format!("Pro layer out of range: {name}").into());
        }
        Ok(Some(layer))
    } else {
        Ok(None)
    }
}

fn tensor_expert(name: &str) -> Result<Option<usize>> {
    if let Some((_, tail)) = name.split_once(".ffn.experts.") {
        let expert = tail
            .split('.')
            .next()
            .ok_or("missing expert index")?
            .parse::<usize>()
            .map_err(|_| "invalid expert index")?;
        if expert >= PRO_EXPERTS {
            return Err(format!("Pro expert out of range: {name}").into());
        }
        Ok(Some(expert))
    } else {
        Ok(None)
    }
}

fn checked_bytes(shape: &[u64], width: u64) -> Result<u64> {
    shape.iter().try_fold(width, |n, dim| {
        n.checked_mul(*dim)
            .ok_or_else(|| "Pro tensor byte count overflows u64".into())
    })
}

// serde_json::Value keeps the last duplicate key. Check the original JSON
// stream first so a duplicate tensor or index entry cannot disappear.
struct UniqueJson;
impl<'de> serde::Deserialize<'de> for UniqueJson {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = UniqueJson;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("JSON with unique object keys")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut map: M,
            ) -> std::result::Result<UniqueJson, M::Error> {
                let mut keys = HashSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !keys.insert(key.clone()) {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate Pro JSON key: {key}"
                        )));
                    }
                    map.next_value::<UniqueJson>()?;
                }
                Ok(UniqueJson)
            }
            fn visit_seq<S: serde::de::SeqAccess<'de>>(
                self,
                mut seq: S,
            ) -> std::result::Result<UniqueJson, S::Error> {
                while seq.next_element::<UniqueJson>()?.is_some() {}
                Ok(UniqueJson)
            }
            fn visit_bool<E: serde::de::Error>(
                self,
                _: bool,
            ) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson)
            }
            fn visit_i64<E: serde::de::Error>(self, _: i64) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson)
            }
            fn visit_u64<E: serde::de::Error>(self, _: u64) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson)
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson)
            }
            fn visit_str<E: serde::de::Error>(self, _: &str) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson)
            }
            fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<UniqueJson, E> {
                Ok(UniqueJson)
            }
        }
        d.deserialize_any(Visitor)
    }
}

fn check_unique_json(bytes: &[u8]) -> Result<()> {
    let _: UniqueJson = serde_json::from_slice(bytes)?;
    Ok(())
}

fn check_shard_json(path: &Path) -> Result<()> {
    let mut file = std::fs::File::open(path)?;
    let mut length = [0; 8];
    file.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    if length == 0 || length > 64 * 1024 * 1024 || length > file.metadata()?.len().saturating_sub(8)
    {
        return Err(format!("Pro invalid header length in {}", path.display()).into());
    }
    let mut bytes = vec![0; length as usize];
    file.read_exact(&mut bytes)?;
    check_unique_json(&bytes)
}

fn validate_regions(checkpoint: &NativeCheckpoint) -> Result<()> {
    for shard in 0..checkpoint.files.len() {
        let mut ranges: Vec<_> = checkpoint
            .tensors
            .iter()
            .filter(|(_, (owner, _))| *owner == shard)
            .map(|(name, (_, info))| (info.data_offsets.0, info.data_offsets.1, name))
            .collect();
        ranges.sort_unstable();
        let mut cursor = 0;
        for (start, end, name) in ranges {
            if start != cursor || end < start {
                return Err(
                    format!("Pro overlapping, inverted or noncontiguous payload: {name}").into(),
                );
            }
            cursor = end;
        }
        if cursor != checkpoint.file_lens[shard] - checkpoint.data_starts[shard] {
            return Err("Pro tensor regions do not cover the shard payload".into());
        }
    }
    Ok(())
}

impl ProCheckpoint {
    pub fn open(root: &Path) -> Result<Self> {
        let bytes = std::fs::read(root.join("config.json"))?;
        check_unique_json(&bytes)?;
        let raw: Value = serde_json::from_slice(&bytes)?;
        let config = ProConfig::from_json(raw)?;
        check_unique_json(&std::fs::read(root.join("model.safetensors.index.json"))?)?;
        let index = safetensors::load_index(&root.join("model.safetensors.index.json"))?;
        for name in index.shard_files() {
            if Path::new(name).components().count() != 1 || name == "." || name == ".." {
                return Err(
                    format!("Pro shard must be a checkpoint-local filename: {name}").into(),
                );
            }
            check_shard_json(&root.join(name))?;
        }
        let (checkpoint, _) = load_safetensors_dir(root)?;
        validate_regions(&checkpoint)?;
        let source = Self {
            config,
            root: root.to_path_buf(),
            checkpoint,
            nextn: nextn_enabled(),
        };
        source.validate_catalog()?;
        Ok(source)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Main layers plus the NextN block when it is enabled.
    pub fn loaded_layers(&self) -> usize {
        if self.nextn { PRO_LAYERS + 1 } else { PRO_LAYERS }
    }
    pub fn tensor_count(&self) -> usize {
        self.checkpoint.tensor_count()
    }

    fn validate_catalog(&self) -> Result<()> {
        self.validate_role_schema()?;
        for name in self.checkpoint.index.weight_map.keys() {
            let info = self
                .checkpoint
                .tensor(name)
                .ok_or("Pro header tensor missing")?;
            let width = match info.dtype {
                Dtype::BF16 => 2,
                Dtype::F32 => 4,
                Dtype::I64 => 8,
                Dtype::I8 | Dtype::F8E4M3 | Dtype::F8E8M0 => 1,
                _ => {
                    return Err(format!(
                        "unsupported official Pro dtype for {name}: {}",
                        info.dtype
                    )
                    .into())
                }
            };
            if Some(checked_bytes(&info.shape, width)?)
                != info.data_offsets.1.checked_sub(info.data_offsets.0)
            {
                return Err(format!("Pro dtype/shape byte range mismatch: {name}").into());
            }
            if !name.starts_with("mtp.") || self.nextn {
                tensor_layer(name)?;
                tensor_expert(name)?;
                if info.dtype == Dtype::F8E8M0 {
                    let weight =
                        super::scale_weight_sibling(name).ok_or("Pro orphan scale name")?;
                    self.spec(&weight)?;
                } else {
                    self.spec(name)?;
                }
            }
        }
        let checked_layers = if self.nextn { PRO_LAYERS + 1 } else { PRO_LAYERS };
        for layer in 0..checked_layers {
            let prefix = layer_prefix(layer);
            for (role, shape) in [
                ("wq_a", vec![1536, 7168]),
                ("wq_b", vec![65536, 1536]),
                ("wo_a", vec![16384, 4096]),
                ("wo_b", vec![7168, 16384]),
                ("wkv", vec![512, 7168]),
            ] {
                self.expect_shape(&format!("{prefix}attn.{role}.weight"), &shape)?;
            }
            for expert in 0..PRO_EXPERTS {
                for role in ["w1", "w2", "w3"] {
                    let shape = if role == "w2" {
                        [7168, 1536]
                    } else {
                        [3072, 3584]
                    };
                    let name = format!("{prefix}ffn.experts.{expert}.{role}.weight");
                    self.expect_shape(&name, &shape)?;
                    if self.checkpoint.tensor(&name).map(|t| &t.dtype) != Some(&Dtype::I8) {
                        return Err(format!(
                            "Pro expert must retain packed MXFP4 I8 bytes: {name}"
                        )
                        .into());
                    }
                    self.spec(&name)?;
                }
            }
        }
        Ok(())
    }

    fn validate_role_schema(&self) -> Result<()> {
        // Geometry-only schema frozen from the audited official headers. It
        // carries neither payloads nor file offsets and cannot supply weights.
        let schema: Value = serde_json::from_str(include_str!("pro_schema.json"))?;
        let mut expected = HashSet::new();
        for (name, role) in schema["global"]
            .as_object()
            .ok_or("invalid Pro global schema")?
        {
            self.expect_role(name, role)?;
            expected.insert(name.clone());
        }
        for layer in 0..PRO_LAYERS {
            let key = format!(
                "{}-{}",
                self.config.compress_ratios[layer],
                if layer < 3 { "hash" } else { "score" }
            );
            let roles = schema["layers"][key]
                .as_object()
                .ok_or("Pro compression profile has no qualified role schema")?;
            for (role, value) in roles {
                let name = format!("layers.{layer}.{role}");
                self.expect_role(&name, value)?;
                expected.insert(name);
            }
        }
        if self.nextn {
            for (role, value) in schema["nextn"].as_object().ok_or("Pro NextN role schema absent")? {
                let name = format!("mtp.0.{role}");
                self.expect_role(&name, value)?;
                expected.insert(name);
            }
        }
        for name in self.checkpoint.index.weight_map.keys() {
            if (!name.starts_with("mtp.") || self.nextn)
                && tensor_expert(name)?.is_none()
                && !expected.contains(name)
            {
                return Err(format!("Pro unexpected main-model tensor: {name}").into());
            }
        }
        Ok(())
    }

    fn expect_role(&self, name: &str, role: &Value) -> Result<()> {
        let info = self
            .checkpoint
            .tensor(name)
            .ok_or_else(|| format!("Pro required tensor absent: {name}"))?;
        if role["dtype"].as_str() != Some(info.dtype.name())
            || role["shape"] != serde_json::json!(info.shape)
        {
            return Err(format!("Pro role dtype/shape mismatch: {name}").into());
        }
        Ok(())
    }

    fn expect_shape(&self, name: &str, shape: &[u64]) -> Result<()> {
        if self.checkpoint.tensor(name).map(|t| t.shape.as_slice()) != Some(shape) {
            return Err(format!("Pro tensor shape mismatch: {name}, expected {shape:?}").into());
        }
        Ok(())
    }

    fn spec(&self, name: &str) -> Result<ProTensorSpec> {
        if name.starts_with("mtp.") && !self.nextn {
            return Err("MTP is not part of the Pro baseline".into());
        }
        let info = self
            .checkpoint
            .tensor(name)
            .ok_or_else(|| format!("Pro tensor missing: {name}"))?;
        let layer = tensor_layer(name)?;
        let expert = tensor_expert(name)?;
        let bytes = info.data_offsets.1 - info.data_offsets.0;
        let (format, scale_bytes, packed_bytes) = match info.dtype {
            Dtype::BF16 => (ProTensorFormat::Bf16, 0, 0),
            Dtype::F32 => (ProTensorFormat::F32, 0, 0),
            Dtype::I64 => (ProTensorFormat::I64, 0, 0),
            Dtype::F8E4M3 | Dtype::I8 => {
                if info.shape.len() != 2 || !name.ends_with(".weight") {
                    return Err(format!("Pro quantized matrix needs a 2-D .weight: {name}").into());
                }
                let scale_name =
                    super::weight_scale_sibling(name).ok_or("missing weight suffix")?;
                let scale = self
                    .checkpoint
                    .tensor(&scale_name)
                    .ok_or_else(|| format!("Pro scale missing: {scale_name}"))?;
                let rows = info.shape[0];
                let cols = info.shape[1];
                let (format, expected, sf_k) = if info.dtype == Dtype::F8E4M3 {
                    (
                        ProTensorFormat::Fp8E4m3Block128,
                        vec![rows.div_ceil(128), cols.div_ceil(128)],
                        cols.div_ceil(128),
                    )
                } else {
                    if expert.is_none() || cols % 16 != 0 {
                        return Err(format!("unsupported Pro I8 matrix: {name}").into());
                    }
                    (
                        ProTensorFormat::Mxfp4Block32,
                        vec![rows, cols / 16],
                        cols / 16,
                    )
                };
                if scale.dtype != Dtype::F8E8M0 || scale.shape != expected {
                    return Err(format!("Pro scale dtype/shape mismatch: {scale_name}").into());
                }
                let packed = rows
                    .div_ceil(4)
                    .checked_mul(4)
                    .and_then(|n| n.checked_mul(sf_k.div_ceil(4)))
                    .and_then(|n| n.checked_mul(4))
                    .ok_or("Pro packed scale byte overflow")?;
                (format, scale.data_offsets.1 - scale.data_offsets.0, packed)
            }
            _ => {
                return Err(format!(
                    "{name}: scale-only or unsupported tensor cannot be read as a weight"
                )
                .into())
            }
        };
        Ok(ProTensorSpec {
            name: name.to_string(),
            shape: info.shape.clone(),
            format,
            source_bytes: bytes
                .checked_add(scale_bytes)
                .ok_or("Pro source bytes overflow")?,
            device_bytes: bytes
                .checked_add(packed_bytes)
                .ok_or("Pro device bytes overflow")?,
            layer,
            expert,
        })
    }

    pub fn plan(&self, rank: ProRank, layers: Option<&[usize]>) -> Result<ProLoadPlan> {
        let limit = if self.nextn { PRO_LAYERS + 1 } else { PRO_LAYERS };
        if let Some(layers) = layers {
            if layers.is_empty() || layers.iter().any(|layer| *layer >= limit) {
                return Err("Pro layer selection must be nonempty and within the loaded layers".into());
            }
        }
        let mut names: Vec<_> = self.checkpoint.index.weight_map.keys().collect();
        names.sort();
        let mut tensors = Vec::new();
        let mut source_bytes = 0u64;
        let mut device_bytes = 0u64;
        for name in names {
            if name.starts_with("mtp.") && !self.nextn {
                continue;
            }
            let info = self
                .checkpoint
                .tensor(name)
                .ok_or("Pro tensor disappeared")?;
            if info.dtype == Dtype::F8E8M0 {
                continue;
            }
            let spec = self.spec(name)?;
            if spec.expert.is_some_and(|expert| !rank.owns(expert)) {
                continue;
            }
            if let (Some(selected), Some(layer)) = (layers, spec.layer) {
                if !selected.contains(&layer) {
                    continue;
                }
            }
            source_bytes = source_bytes
                .checked_add(spec.source_bytes)
                .ok_or("Pro rank source bytes overflow")?;
            device_bytes = device_bytes
                .checked_add(spec.device_bytes)
                .ok_or("Pro rank device bytes overflow")?;
            tensors.push(spec);
        }
        Ok(ProLoadPlan {
            rank,
            tensors,
            source_bytes,
            device_bytes,
            mtp_loaded: self.nextn,
        })
    }

    /// SGLang's fused WQA/WKV checkpoint layout for a replicated Pro layer.
    pub fn read_fused_wqkv(&self, layer: usize) -> Result<ProHostTensor> {
        if layer >= self.loaded_layers() {
            return Err("Pro fused WQA/WKV layer is outside the official main layers".into());
        }
        let prefix = layer_prefix(layer);
        let q = format!("{prefix}attn.wq_a.weight");
        let kv = format!("{prefix}attn.wkv.weight");
        for (name, rows) in [(&q, PRO_WQKV_Q), (&kv, PRO_WQKV_KV)] {
            let spec = self.spec(name)?;
            if spec.format != ProTensorFormat::Fp8E4m3Block128
                || spec.shape != [rows as u64, PRO_WQKV_HIDDEN as u64]
                || spec.expert.is_some()
            {
                return Err(format!("Pro fused WQA/WKV source geometry differs: {name}").into());
            }
        }

        // The two output ranges meet at a 128-row block boundary. Concatenating
        // the raw blocks before packing preserves the fused MN stride.
        let mut weight = self.checkpoint.read(&q)?;
        weight.extend(self.checkpoint.read(&kv)?);
        let mut scales = self.checkpoint.read(&format!("{prefix}attn.wq_a.scale"))?;
        scales.extend(self.checkpoint.read(&format!("{prefix}attn.wkv.scale"))?);
        let gran = 128;
        let sf_k = PRO_WQKV_HIDDEN / gran;
        if weight.len() != PRO_WQKV_ROWS * PRO_WQKV_HIDDEN
            || weight.iter().any(|value| value & 0x7f == 0x7f)
            || scales.contains(&255)
        {
            return Err("Pro fused WQA/WKV source contains invalid E4M3 or E8M0 bytes".into());
        }
        let sf_packed = pack_ue8m0_mn_major(&scales, PRO_WQKV_ROWS, sf_k, gran)?;
        Ok(ProHostTensor::Fp8(NativeFp8Layout {
            name: format!("{prefix}attn.wqkv_a.weight"),
            rows: PRO_WQKV_ROWS,
            cols: PRO_WQKV_HIDDEN,
            gran_mn: gran,
            gran_k: gran,
            sf_k,
            tma_mn: PRO_WQKV_ROWS,
            packed_sf_k: sf_k.div_ceil(4),
            weight,
            sf_packed,
        }))
    }

    /// Read the native FP8 WoA operand in the grouped scale layout consumed by
    /// DeepGEMM `fp8_einsum("bhr,hdr->bhd")`. Dense WoA is replicated on DP8.
    pub fn read_woa_fp8(&self, layer: usize) -> Result<ProWoaFp8> {
        if layer >= self.loaded_layers() {
            return Err("Pro WoA FP8 layer is outside the loaded layers".into());
        }
        let prefix = layer_prefix(layer);
        let name = format!("{prefix}attn.wo_a.weight");
        let spec = self.spec(&name)?;
        if spec.format != ProTensorFormat::Fp8E4m3Block128
            || spec.shape != [(ProWoaFp8::GROUPS * ProWoaFp8::N) as u64, ProWoaFp8::K as u64]
        {
            return Err("Pro WoA FP8 weight has unexpected dtype or grouped geometry".into());
        }
        let scale = self.checkpoint.read(&format!("{prefix}attn.wo_a.scale"))?;
        let sf_packed = ProWoaFp8::pack_scales(&scale)?;
        let weight = self.checkpoint.read(&name)?;
        if weight.len() != ProWoaFp8::WEIGHT_BYTES {
            return Err("Pro WoA FP8 weight has an unexpected byte extent".into());
        }
        Ok(ProWoaFp8 { weight, sf_packed })
    }

    pub(super) fn read_bf16_tp_head(&self, rank: ProRank) -> Result<Vec<u8>> {
        const NAME: &str = "head.weight";
        let spec = self.spec(NAME)?;
        if spec.shape != [129280, 7168] || spec.format != ProTensorFormat::Bf16
            || spec.source_bytes != 129280 * 7168 * 2
        {
            return Err("Pro TP8 head source is not the official BF16 vocabulary matrix".into());
        }
        let bytes = spec.source_bytes / 8;
        self.checkpoint.read_range(NAME, rank.rank() as u64 * bytes, bytes)
    }

    /// The rank check precedes any payload read, including raw packed bytes.
    pub fn read(&self, rank: ProRank, name: &str) -> Result<ProHostTensor> {
        let spec = self.spec(name)?;
        if spec.expert.is_some_and(|expert| !rank.owns(expert)) {
            return Err(format!("Pro rank {} does not own {name}", rank.rank()).into());
        }
        match spec.format {
            ProTensorFormat::Fp8E4m3Block128 => Ok(ProHostTensor::Fp8(NativeFp8Layout::build(
                &self.checkpoint,
                name,
            )?)),
            ProTensorFormat::Mxfp4Block32 => Ok(ProHostTensor::Mxfp4(NativeMxfp4Layout::build(
                &self.checkpoint,
                name,
            )?)),
            _ => Ok(ProHostTensor::Raw {
                spec,
                bytes: self.checkpoint.read(name)?,
            }),
        }
    }
}

/// Host image of the source-native FP8 WoA B operand and its DeepGEMM scales.
pub struct ProWoaFp8 {
    /// E4M3 bytes, contiguous [group, N, K], copied verbatim from safetensors.
    pub weight: Vec<u8>,
    /// Little-endian int32 words, logical [group, N, packed K] and MN-major per group.
    pub sf_packed: Vec<u32>,
}

impl ProWoaFp8 {
    pub const GROUPS: usize = 16;
    pub const N: usize = 1024;
    pub const K: usize = 4096;
    pub const WEIGHT_BYTES: usize = Self::GROUPS * Self::N * Self::K;
    const GRAN: usize = 128;
    const SCALE_K: usize = Self::K / Self::GRAN;
    const SCALE_GROUP_BYTES: usize = (Self::N / Self::GRAN) * Self::SCALE_K;
    pub const SCALE_SHAPE: [usize; 3] = [Self::GROUPS, Self::N, Self::SCALE_K / 4];
    pub const SCALE_STRIDES: [usize; 3] = [Self::N * (Self::SCALE_K / 4), 1, Self::N];

    fn pack_scales(raw: &[u8]) -> Result<Vec<u32>> {
        if raw.len() != Self::GROUPS * Self::SCALE_GROUP_BYTES || raw.contains(&u8::MAX) {
            return Err("Pro WoA FP8 scale has invalid UE8M0 bytes or extent".into());
        }
        let mut packed = Vec::with_capacity(Self::GROUPS * Self::SCALE_STRIDES[0]);
        for group in raw.chunks_exact(Self::SCALE_GROUP_BYTES) {
            // SGLang uses recipe (1,128,128), is_sfa=false and num_groups=16.
            // Broadcast and transpose independently within each weight group.
            packed.extend(super::pack_ue8m0_mn_major(group, Self::N, Self::SCALE_K, Self::GRAN)?);
        }
        Ok(packed)
    }
}

pub enum ProHostTensor {
    Raw { spec: ProTensorSpec, bytes: Vec<u8> },
    Fp8(NativeFp8Layout),
    Mxfp4(NativeMxfp4Layout),
}

impl ProHostTensor {
    pub fn weight_bytes(&self) -> &[u8] {
        match self {
            Self::Raw { bytes, .. } => bytes,
            Self::Fp8(t) => &t.weight,
            Self::Mxfp4(t) => &t.weight,
        }
    }
    pub fn scale_bytes(&self) -> Vec<u8> {
        match self {
            Self::Raw { .. } => Vec::new(),
            Self::Fp8(t) => packed_sf_bytes(&t.sf_packed),
            Self::Mxfp4(t) => packed_sf_bytes(&t.sf_packed),
        }
    }
    pub fn upload(&self) -> Result<ProDeviceTensor> {
        let scales = self.scale_bytes();
        Ok(ProDeviceTensor {
            weight: strict_upload(self.weight_bytes())?,
            scales: if scales.is_empty() {
                None
            } else {
                Some(strict_upload(&scales)?)
            },
        })
    }
}

fn strict_upload(bytes: &[u8]) -> Result<DeviceBuf> {
    let mut buffer = DeviceBuf::alloc(bytes.len())?;
    if buffer.is_pinned() || buffer.device() != ig_kernels::get_device() {
        return Err("Pro weight allocation must be resident on the selected device".into());
    }
    buffer.write(0, bytes)?;
    Ok(buffer)
}

pub fn pro_check_budget(required: u64, free: u64, reserve: u64) -> Result<()> {
    let total = required
        .checked_add(reserve)
        .ok_or("Pro allocation budget overflow")?;
    if total > free {
        return Err(format!(
            "Pro HBM budget: weights {required} + reserve {reserve} > free {free}"
        )
        .into());
    }
    Ok(())
}

/// Serving-time HBM budget state. Startup (load, graph verification and
/// capture, prime) keeps the budget hard; from the first served step on, a
/// shortfall against the reserve is a *dip*: counted and logged with the step
/// that triggered it, and the allocation goes ahead. A real OOM still fails
/// the allocation itself (and exits the worker); a dip only spends reserve.
pub mod pro_hbm_serving {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Mutex;

    static SERVING: AtomicBool = AtomicBool::new(false);
    static DIPS: AtomicU64 = AtomicU64::new(0);
    static STEP: Mutex<String> = Mutex::new(String::new());

    /// The worker is serving `shape` (a one-line description of its step).
    pub fn note_step(shape: String) {
        *STEP.lock().unwrap_or_else(|poison| poison.into_inner()) = shape;
        SERVING.store(true, Ordering::Release);
    }
    pub fn serving() -> bool {
        SERVING.load(Ordering::Acquire)
    }
    /// Serving-time budget dips since the worker started.
    pub fn dips() -> u64 {
        DIPS.load(Ordering::Relaxed)
    }
    pub(crate) fn record(required: u64, free: u64, reserve: u64, site: &str) {
        let count = DIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let shortfall = (required + reserve).saturating_sub(free);
        let step = STEP.lock().unwrap_or_else(|poison| poison.into_inner()).clone();
        eprintln!(
            "PRO_HBM_RESERVE_DIP {}",
            serde_json::json!({"count": count, "required": required, "reserve": reserve,
                               "free": free, "shortfall": shortfall, "caller": site, "step": step})
        );
    }
}

/// [`pro_check_budget`] for an operator: hard at startup; while serving, a
/// shortfall is recorded as a dip and the caller allocates anyway.
/// `site` names the budgeting call for the dip log.
pub fn pro_operator_budget(required: u64, free: u64, reserve: u64, serving: bool, site: &str) -> Result<()> {
    match pro_check_budget(required, free, reserve) {
        Err(_) if serving && required.checked_add(reserve).is_some() => {
            pro_hbm_serving::record(required, free, reserve, site);
            Ok(())
        }
        other => other,
    }
}

pub struct ProDeviceTensor {
    pub weight: DeviceBuf,
    pub scales: Option<DeviceBuf>,
}

impl ProDeviceTensor {
    pub fn verify(&self, host: &ProHostTensor) -> Result<()> {
        let mut bytes = vec![0; self.weight.bytes()];
        self.weight.read(0, &mut bytes)?;
        if bytes != host.weight_bytes() {
            return Err("Pro device weight bytes differ from official source".into());
        }
        let expected = host.scale_bytes();
        if let Some(scales) = &self.scales {
            let mut actual = vec![0; scales.bytes()];
            scales.read(0, &mut actual)?;
            if actual != expected {
                return Err("Pro device packed scale bytes differ from source layout".into());
            }
        } else if !expected.is_empty() {
            return Err("Pro device scale allocation is absent".into());
        }
        Ok(())
    }
}

pub struct ProDeviceExpertLayer {
    pub layer: usize,
    pub rank: ProRank,
    pub gate_up: ProDeviceTensor,
    pub down: ProDeviceTensor,
    pub gate_rows: usize,
    pub gate_cols_packed: usize,
    pub down_rows: usize,
    pub down_cols_packed: usize,
}

fn upload_expert_layer(
    layer: usize, rank: ProRank, mut host: NativeExpertArena,
) -> Result<ProDeviceExpertLayer> {
    let gate = host.merged_gate_up.take().ok_or("Pro merged gate/up image absent")?;
    let gate_sf = host.merged_gate_up_sf.take().ok_or("Pro merged gate/up scale image absent")?;
    let gate_sf = packed_sf_bytes(&gate_sf);
    let down_sf = packed_sf_bytes(&host.down_sf);
    let gate_up = ProDeviceTensor {
        weight: strict_upload(&gate)?,
        scales: Some(strict_upload(&gate_sf)?),
    };
    let down = ProDeviceTensor {
        weight: strict_upload(&host.down)?,
        scales: Some(strict_upload(&down_sf)?),
    };
    Ok(ProDeviceExpertLayer {
        layer,
        rank,
        gate_up,
        down,
        gate_rows: host.gate_rows,
        gate_cols_packed: host.gate_cols_packed,
        down_rows: host.down_rows,
        down_cols_packed: host.down_cols_packed,
    })
}

const MMAP_PROBE_LAYER: usize = 2;
const GATE_ROWS: usize = 3072;
const GATE_COLS: usize = 3584;
const DOWN_ROWS: usize = 7168;
const DOWN_COLS: usize = 1536;
const MMAP_ROLES: [(&str, usize, usize); 3] = [
    ("w1", GATE_ROWS, GATE_COLS),
    ("w3", GATE_ROWS, GATE_COLS),
    ("w2", DOWN_ROWS, DOWN_COLS),
];

fn mmap_weight_offset(local_expert: usize, role: usize) -> usize {
    let (_, rows, cols) = MMAP_ROLES[role];
    let slot = if role < 2 { 2 * local_expert + role } else { local_expert };
    slot * rows * cols
}

fn exact_resident_bytes(bytes: usize) -> Result<DeviceBuf> {
    let buffer = DeviceBuf::alloc(bytes)?;
    if buffer.is_pinned() || buffer.device() != ig_kernels::get_device() {
        return Err("Pro mmap loader did not allocate on its selected device".into());
    }
    Ok(buffer)
}

fn digest_device(buffer: &DeviceBuf, scratch: &mut [u8]) -> Result<String> {
    let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
    for start in (0..buffer.bytes()).step_by(scratch.len()) {
        let end = buffer.bytes().min(start + scratch.len());
        let slice = &mut scratch[..end - start];
        buffer.read(start, slice)?;
        digest.update(slice);
    }
    Ok(digest.finish().as_ref().iter().map(|byte| format!("{byte:02x}")).collect())
}

fn expert_image_record(image: &ProDeviceExpertLayer, scratch: &mut [u8]) -> Result<Value> {
    let mut packed = serde_json::Map::new();
    for (name, buffer) in [
        ("w13", &image.gate_up.weight),
        ("w13_scales", image.gate_up.scales.as_ref().ok_or("Pro W13 scales missing")?),
        ("w2", &image.down.weight),
        ("w2_scales", image.down.scales.as_ref().ok_or("Pro W2 scales missing")?),
    ] {
        packed.insert(name.into(), serde_json::json!({
            "bytes": buffer.bytes(), "sha256": digest_device(buffer, scratch)?,
        }));
    }
    Ok(Value::Object(packed))
}

#[derive(Deserialize)]
pub(super) struct ExpertMmapReceipt {
    schema: u32,
    status: String,
    checkpoint_path: PathBuf,
    shard_count: usize,
    shards: Vec<ExpertMmapShard>,
}

#[derive(Deserialize)]
struct ExpertMmapShard {
    name: String,
    device: u64,
    inode: u64,
    size: u64,
    mtime_ns: i64,
}

impl ExpertMmapShard {
    fn check(&self, file: &std::fs::File) -> Result<()> {
        let meta = file.metadata()?;
        let mtime_ns = meta.mtime().checked_mul(1_000_000_000)
            .and_then(|seconds| seconds.checked_add(meta.mtime_nsec()));
        if !meta.is_file() || (meta.dev(), meta.ino(), meta.len(), mtime_ns)
            != (self.device, self.inode, self.size, Some(self.mtime_ns))
        {
            return Err(format!("Pro mmap checkpoint file identity differs: {}", self.name).into());
        }
        Ok(())
    }
}

impl ExpertMmapReceipt {
    /// The receipt is `PRO_CHECKPOINT_RECEIPT` (written by `inferground serve` at
    /// launch from the shards' file identities), else `<checkpoint>.json` beside the
    /// checkpoint directory (the verified overlay of the official runs). Its SHA-256
    /// is pinned by the caller.
    fn verify(checkpoint: &NativeCheckpoint, root: &Path, expected_sha256: &str) -> Result<Self> {
        let root = root.canonicalize()?;
        let path = std::env::var_os("PRO_CHECKPOINT_RECEIPT").map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.with_extension("json"));
        let mut bytes = Vec::new();
        std::fs::File::open(&path)?.take(65_537).read_to_end(&mut bytes)?;
        let receipt = Self::from_bytes(&root, &bytes, expected_sha256)?;
        receipt.check(checkpoint)?;
        Ok(receipt)
    }

    fn from_bytes(root: &Path, data: &[u8], expected_sha256: &str) -> Result<Self> {
        if data.len() > 65_536 || sha256_hex(data) != expected_sha256 {
            return Err("Pro mmap checkpoint receipt SHA-256 differs".into());
        }
        check_unique_json(data)?;
        let receipt: Self = serde_json::from_slice(data)?;
        if receipt.schema != 1
            || !matches!(receipt.status.as_str(), "VERIFIED_PRO_CHECKPOINT_OVERLAY" | "PRO_CHECKPOINT_IDENTITY")
            || receipt.checkpoint_path != root || receipt.shard_count != receipt.shards.len()
        {
            return Err("Pro mmap checkpoint receipt schema, path, or shard count differs".into());
        }
        Ok(receipt)
    }

    fn check(&self, checkpoint: &NativeCheckpoint) -> Result<()> {
        let shards: BTreeMap<_, _> = self.shards.iter().map(|shard| (shard.name.as_str(), shard)).collect();
        if shards.len() != self.shard_count || shards.len() != checkpoint.files.len() {
            return Err("Pro mmap checkpoint receipt shard coverage differs".into());
        }
        for (name, file) in checkpoint.shard_names.iter().zip(&checkpoint.files) {
            shards.get(name.as_str()).ok_or("Pro mmap checkpoint shard not covered")?.check(file)?;
        }
        Ok(())
    }
}

fn sha256_hex(data: &[u8]) -> String {
    ring::digest::digest(&ring::digest::SHA256, data).as_ref()
        .iter().map(|byte| format!("{byte:02x}")).collect()
}

struct ExpertMmapCopy {
    name: String,
    offset: usize,
    bytes: usize,
    gate_up: bool,
}

struct ExpertMmapLayer {
    scales: [Vec<u8>; 2],
    copies: Vec<ExpertMmapCopy>,
}

fn write_mmap_expert_data(target: &mut DeviceBuf, offset: usize, bytes: &[u8]) -> Result<()> {
    if let Err(error) = target.write(offset, bytes) {
        // Ensure a failed copy frees no mapping or auxiliary scale buffer
        // that the per-thread stream might still be using.
        if ig_kernels::sync_per_thread().is_err() {
            std::process::abort();
        }
        return Err(error.into());
    }
    Ok(())
}

#[derive(Default)]
struct ExpertMmapUpload {
    device_allocate_s: f64,
    mmap_open_s: f64,
    weight_copy_including_page_faults_s: f64,
    scale_copy_s: f64,
}

impl ProCheckpoint {
    /// Prepare the old MN-major and W13 adjacency scales without materializing
    /// host weight images. W1/W3 have the same packed column count.
    fn prepare_mmap_expert_layer(&self, layer: usize, rank: ProRank) -> Result<ExpertMmapLayer> {
        if layer >= self.loaded_layers() {
            return Err("Pro mmap expert layer is outside the main model".into());
        }
        let prefix = layer_prefix(layer);
        let gate_words = GATE_ROWS * (GATE_COLS / 16).div_ceil(4);
        let down_words = DOWN_ROWS * (DOWN_COLS / 16).div_ceil(4);
        let mut gate_scale = vec![0; PRO_LOCAL_EXPERTS * 2 * gate_words];
        let mut down_scale = vec![0; PRO_LOCAL_EXPERTS * down_words];
        let mut copies = Vec::with_capacity(PRO_LOCAL_EXPERTS * MMAP_ROLES.len());
        let experts = match r3_expert_placement()? {
            Some(placement) => placement.rank_experts(rank, layer),
            None => (rank.first_expert()..rank.end_expert()).collect(),
        };
        for (local, expert) in experts.into_iter().enumerate() {
            for (role, (projection, rows, cols)) in MMAP_ROLES.into_iter().enumerate() {
                let path = format!("{prefix}ffn.experts.{expert}.{projection}.weight");
                let spec = self.spec(&path)?;
                if spec.expert != Some(expert) || spec.layer != Some(layer)
                    || spec.shape != [rows as u64, cols as u64]
                    || spec.format != ProTensorFormat::Mxfp4Block32
                {
                    return Err(format!("Pro mmap expert does not match its rank/layer/role: {path}").into());
                }
                let scale = super::weight_scale_sibling(&path).ok_or("Pro mmap scale name missing")?;
                let raw = self.checkpoint.read(&scale)?;
                let packed = super::pack_ue8m0_mn_major(&raw, rows, cols / 16, 1)?;
                if role < 2 {
                    let begin = local * 2 * gate_words;
                    for (col, block) in packed.chunks_exact(rows).enumerate() {
                        let offset = begin + (2 * col + role) * rows;
                        gate_scale[offset..offset + rows].copy_from_slice(block);
                    }
                } else {
                    let offset = local * down_words;
                    down_scale[offset..offset + down_words].copy_from_slice(&packed);
                }
                copies.push(ExpertMmapCopy {
                    name: path,
                    offset: mmap_weight_offset(local, role),
                    bytes: rows * cols,
                    gate_up: role < 2,
                });
            }
        }
        let scales = [packed_sf_bytes(&gate_scale), packed_sf_bytes(&down_scale)];
        Ok(ExpertMmapLayer { scales, copies })
    }

    /// The checked source descriptors and their data must remain immutable.
    unsafe fn upload_mmap_expert_layer(
        &self, layer: usize, rank: ProRank, prepared: ExpertMmapLayer,
    ) -> Result<(ProDeviceExpertLayer, ExpertMmapUpload)> {
        let ExpertMmapLayer { scales: [gate_scale, down_scale], copies } = prepared;
        let allocate_start = Instant::now();
        let mut w13 = exact_resident_bytes(PRO_LOCAL_EXPERTS * 2 * GATE_ROWS * GATE_COLS)?;
        let mut w2 = exact_resident_bytes(PRO_LOCAL_EXPERTS * DOWN_ROWS * DOWN_COLS)?;
        let mut w13_scale = exact_resident_bytes(gate_scale.len())?;
        let mut w2_scale = exact_resident_bytes(down_scale.len())?;
        let allocate_seconds = allocate_start.elapsed().as_secs_f64();
        let mut map_seconds = 0.0;
        let mut weight_seconds = 0.0;
        for copy in copies {
            let map_start = Instant::now();
            let source = unsafe { self.checkpoint.map_range(&copy.name, 0, copy.bytes as u64)? };
            map_seconds += map_start.elapsed().as_secs_f64();
            let output = if copy.gate_up { &mut w13 } else { &mut w2 };
            let copy_start = Instant::now();
            write_mmap_expert_data(output, copy.offset, source.bytes())?;
            weight_seconds += copy_start.elapsed().as_secs_f64();
        }
        let scale_start = Instant::now();
        write_mmap_expert_data(&mut w13_scale, 0, &gate_scale)?;
        write_mmap_expert_data(&mut w2_scale, 0, &down_scale)?;
        let scale_seconds = scale_start.elapsed().as_secs_f64();
        let device = ProDeviceExpertLayer {
            layer,
            rank,
            gate_up: ProDeviceTensor { weight: w13, scales: Some(w13_scale) },
            down: ProDeviceTensor { weight: w2, scales: Some(w2_scale) },
            gate_rows: GATE_ROWS,
            gate_cols_packed: GATE_COLS,
            down_rows: DOWN_ROWS,
            down_cols_packed: DOWN_COLS,
        };
        Ok((device, ExpertMmapUpload {
            device_allocate_s: allocate_seconds,
            mmap_open_s: map_seconds,
            weight_copy_including_page_faults_s: weight_seconds,
            scale_copy_s: scale_seconds,
        }))
    }

    /// One-rank A/B/A loader witness using the verified official checkpoint.
    /// No dense, shared, attention, communicator or other expert layer is loaded.
    ///
    /// # Safety
    /// The caller must use the immutable, independently verified checkpoint.
    /// Mapped file contents and lengths must remain fixed for this command.
    pub unsafe fn expert_mmap_layer2_check(&self, rank: ProRank, reserve: u64) -> Result<Value> {
        if rank.rank() != 0 || ig_kernels::get_device() != 0 {
            return Err("Pro mmap witness requires official rank 0 on visible device 0".into());
        }
        let owner = super::pro_ops::ProOperatorOwner::new(0, reserve)?;
        let local = (rank.first_expert()..rank.end_expert()).collect::<Vec<_>>();
        let layer_bytes = PRO_LOCAL_EXPERTS
            * (2 * GATE_ROWS * GATE_COLS + DOWN_ROWS * DOWN_COLS) * 17 / 16;
        owner.budget(layer_bytes as u64)?;
        let mut scratch = vec![0; 4 << 20];
        let baseline = |scratch: &mut [u8]| -> Result<(Value, Value)> {
            let source_start = Instant::now();
            let host = NativeExpertArena::build_layer_merged(&self.checkpoint, MMAP_PROBE_LAYER, &local)?;
            let prepared = source_start.elapsed().as_secs_f64();
            let upload_start = Instant::now();
            let device = upload_expert_layer(MMAP_PROBE_LAYER, rank, host)?;
            let uploaded = upload_start.elapsed().as_secs_f64();
            let compare_start = Instant::now();
            let image = expert_image_record(&device, scratch)?;
            Ok((image, serde_json::json!({
                "host_prepare_s": prepared, "allocate_and_upload_s": uploaded,
                "host_to_device_s": prepared + uploaded, "weight_copies": 2, "scale_copies": 2,
                "readback_hash_s": compare_start.elapsed().as_secs_f64(),
            })))
        };
        let (before, before_time) = baseline(&mut scratch)?;

        let (mapped, mapped_time) = {
            let prepare_start = Instant::now();
            let prepared = self.prepare_mmap_expert_layer(MMAP_PROBE_LAYER, rank)?;
            let prepare_seconds = prepare_start.elapsed().as_secs_f64();
            let weight_copies = prepared.copies.len();
            let (device, times) = unsafe { self.upload_mmap_expert_layer(MMAP_PROBE_LAYER, rank, prepared)? };
            let host_to_device = prepare_start.elapsed().as_secs_f64();
            let compare_start = Instant::now();
            let image = expert_image_record(&device, &mut scratch)?;
            (image, serde_json::json!({
                "host_prepare_s": prepare_seconds, "device_allocate_s": times.device_allocate_s,
                "host_to_device_s": host_to_device, "mmap_open_s": times.mmap_open_s, "weight_copy_including_page_faults_s": times.weight_copy_including_page_faults_s,
                "scale_copy_s": times.scale_copy_s, "weight_copies": weight_copies, "scale_copies": 2,
                "readback_hash_s": compare_start.elapsed().as_secs_f64(),
            }))
        };
        let (after, after_time) = baseline(&mut scratch)?;
        if before != mapped || mapped != after {
            return Err("Pro mmap layer 2 staged device weights or scales differ from legacy bytes".into());
        }
        Ok(serde_json::json!({
            "verdict": "NATIVE_PRO_LAYER2_MMAP_DEVICE_IMAGE_MATCH",
            "rank": rank.rank(), "device": owner.device, "layer": MMAP_PROBE_LAYER,
            "experts": PRO_LOCAL_EXPERTS, "sequence": ["pread", "mmap", "pread"],
            "legacy_before": before_time, "mmap": mapped_time, "legacy_after": after_time,
            "image": mapped, "total_device_bytes": layer_bytes, "readback_chunk_bytes": scratch.len(),
            "scope": "one-layer routed expert input before MegaMoE repack",
        }))
    }
}

/// Device owners are dropped before the source files. Each upload drains its
/// own thread's CUDA stream before releasing host staging.
pub struct ProDeviceWeights {
    pub dense: BTreeMap<String, ProDeviceTensor>,
    pub experts: Vec<ProDeviceExpertLayer>,
    pub plan: ProLoadPlan,
    pub device: i32,
    pub uploaded_bytes: u64,
    pub load_pipeline: super::ProLoadPipelineStats,
    pub source: Arc<ProCheckpoint>,
}

impl ProCheckpoint {
    /// Ordered, bounded CPU preparation; the consumer runs on this rank thread.
    pub fn visit_host_expert_layers<F>(
        &self,
        rank: ProRank,
        layers: &[usize],
        threads: usize,
        consume: F,
    ) -> Result<super::ProLoadPipelineStats>
    where
        F: FnMut(usize, NativeExpertArena) -> Result<()>,
    {
        let local = self.prepare_expert_prefetch(rank, layers, threads, false)?;
        super::pro_host_prefetch::ordered_prefetch(
            layers,
            threads,
            |layer| NativeExpertArena::build_prefix_merged(&self.checkpoint, &layer_prefix(layer), &local),
            consume,
        )
    }

    fn prepare_expert_prefetch(
        &self, rank: ProRank, layers: &[usize], threads: usize, mmap_weights: bool,
    ) -> Result<Vec<usize>> {
        validate_host_load_layers(layers, threads)?;
        let arena_bytes = (PRO_LOCAL_EXPERTS as u64)
            .checked_mul(self.config.hidden as u64)
            .and_then(|n| n.checked_mul(self.config.expert_intermediate as u64))
            .and_then(|n| n.checked_mul(3))
            .ok_or("Pro host arena budget overflows")?;
        // For mmap, budget the scale images. The staging multiplier in
        // check_host_load_budget covers the two scale representations and
        // one in-use mapped projection for each worker. Unused file pages
        // may remain in the kernel's reclaimable page cache.
        let arena_bytes = arena_bytes / 32 + if mmap_weights { 0 } else { arena_bytes / 2 };
        let available = std::fs::read_to_string("/proc/meminfo")?
            .lines()
            .find_map(|line| {
                line.strip_prefix("MemAvailable:")
                    .and_then(|value| value.split_whitespace().next())
                    .and_then(|value| value.parse::<u64>().ok())
            })
            .ok_or("Pro loader cannot read MemAvailable")?
            .checked_mul(1024)
            .ok_or("Pro host memory bytes overflow")?;
        check_host_load_budget(arena_bytes, threads.min(layers.len()), available)?;
        Ok((rank.first_expert()..rank.end_expert()).collect())
    }

    /// CPU-only official-image comparison, with an explicit eight-layer cap.
    pub fn host_prefetch_check(
        &self,
        rank: ProRank,
        layers: &[usize],
        threads: usize,
    ) -> Result<Value> {
        validate_host_load_layers(layers, threads)?;
        if layers.len() > 8 {
            return Err("Pro CPU load check is limited to eight layers".into());
        }
        let mut expected = BTreeMap::new();
        let serial = self.visit_host_expert_layers(rank, layers, 1, |layer, image| {
            if expected.insert(layer, image).is_some() {
                return Err("Pro CPU serial image duplicated".into());
            }
            Ok(())
        })?;
        let mut bytes = 0u64;
        let parallel = self.visit_host_expert_layers(rank, layers, threads, |layer, image| {
            let original = expected
                .remove(&layer)
                .ok_or("Pro CPU reference layer absent")?;
            if !host_images_equal(&original, &image) {
                return Err(
                    format!("Pro CPU load image bytes or geometry differ in layer{layer}").into(),
                );
            }
            bytes += image.merged_gate_up.as_ref().map_or(0, |v| v.len()) as u64
                + image.down.len() as u64
                + 4 * (image.merged_gate_up_sf.as_ref().map_or(0, |v| v.len())
                    + image.down_sf.len()) as u64;
            Ok(())
        })?;
        if !expected.is_empty() {
            return Err("Pro CPU load check missed a layer".into());
        }
        Ok(
            serde_json::json!({"verdict":"HOST_LOAD_BYTES_EXACT_PASS","gpu_used":false,
            "rank":rank.rank(),"layers":layers,"configured_threads":threads,"compared_bytes":bytes,
            "serial":serial,"parallel":parallel,"all_weight_and_scale_bytes_equal":true}),
        )
    }

    pub fn load_rank(
        self: &Arc<Self>,
        rank: ProRank,
        layers: Option<&[usize]>,
        reserve: u64,
    ) -> Result<ProDeviceWeights> {
        self.load_rank_impl(rank, layers, reserve, false, None)
    }
    /// Resident routed experts only; production consumers load each dense role once.
    pub fn load_rank_experts(
        self: &Arc<Self>,
        rank: ProRank,
        layers: Option<&[usize]>,
        reserve: u64,
    ) -> Result<ProDeviceWeights> {
        self.load_rank_impl(rank, layers, reserve, true, None)
    }

    pub(super) fn verify_expert_mmap(&self, receipt_sha256: &str) -> Result<ExpertMmapReceipt> {
        ExpertMmapReceipt::verify(&self.checkpoint, &self.root, receipt_sha256)
    }

    pub(super) fn load_rank_experts_mapped(
        self: &Arc<Self>,
        rank: ProRank,
        reserve: u64,
        receipt: &ExpertMmapReceipt,
    ) -> Result<ProDeviceWeights> {
        receipt.check(&self.checkpoint)?;
        let weights = self.load_rank_impl(rank, None, reserve, true, Some(receipt))?;
        receipt.check(&self.checkpoint)?;
        Ok(weights)
    }

    fn load_rank_impl(
        self: &Arc<Self>,
        rank: ProRank,
        layers: Option<&[usize]>,
        reserve: u64,
        experts_only: bool,
        verified_mmap: Option<&ExpertMmapReceipt>,
    ) -> Result<ProDeviceWeights> {
        let mut plan = self.plan(rank, layers)?;
        if experts_only {
            plan.tensors.retain(|t| t.expert.is_some());
            plan.source_bytes = plan.tensors.iter().map(|t| t.source_bytes).sum();
            plan.device_bytes = plan.tensors.iter().map(|t| t.device_bytes).sum();
        }
        let device = ig_kernels::get_device();
        let (free, _) = ig_kernels::mem_info(device)?;
        pro_check_budget(plan.device_bytes, free as u64, reserve)?;
        let mut dense = BTreeMap::new();
        let mut uploaded_bytes = 0u64;
        for spec in plan.tensors.iter().filter(|tensor| tensor.expert.is_none()) {
            let host = self.read(rank, &spec.name)?;
            let tensor = host.upload()?;
            uploaded_bytes += tensor.weight.bytes() as u64
                + tensor.scales.as_ref().map_or(0, |b| b.bytes() as u64);
            dense.insert(spec.name.clone(), tensor);
        }
        let selected: Vec<_> = layers.map_or_else(
            || (0..self.loaded_layers()).collect(),
            |values| {
                let mut values = values.to_vec();
                values.sort_unstable();
                values.dedup();
                values
            },
        );
        let mut experts = Vec::with_capacity(selected.len());
        let threads = std::env::var("IG_PRO_LOAD_THREADS");
        let threads = match threads {
            Ok(value) => super::pro_host_prefetch::parse_load_threads(Some(&value))?,
            Err(std::env::VarError::NotPresent) => {
                super::pro_host_prefetch::parse_load_threads(None)?
            }
            Err(_) => return Err("IG_PRO_LOAD_THREADS is not valid UTF8".into()),
        };
        let mut consume = |layer: usize, device_layer: ProDeviceExpertLayer| {
            if device_layer.layer != layer || device_layer.rank != rank {
                return Err("Pro expert upload changed its rank or layer owner".into());
            }
            uploaded_bytes += [&device_layer.gate_up, &device_layer.down]
                .iter()
                .map(|tensor| {
                    tensor.weight.bytes() as u64
                        + tensor.scales.as_ref().map_or(0, |scale| scale.bytes() as u64)
                })
                .sum::<u64>();
            experts.push(device_layer);
            if std::env::var("IG_PRO_LOAD_TRACE").as_deref() == Ok("1")
                && (experts.len().is_multiple_of(8) || experts.len() == selected.len())
            {
                eprintln!(
                    "PRO_LOAD_EXPERT rank={} completed={} total={} threads={}",
                    rank.rank(),
                    experts.len(),
                    selected.len(),
                    threads
                );
            }
            Ok(())
        };
        let load_pipeline = if experts_only {
            // Pinned SGLang dispatches CPU weight loads to CUDA-device-bound workers.
            // Keep the same bounded ordering and retire the uploads on the rank owner.
            if verified_mmap.is_none() && r3_expert_placement()?.is_some() {
                return Err("R3 expert placement requires the verified expert mmap loader".into());
            }
            let local = self.prepare_expert_prefetch(rank, &selected, threads, verified_mmap.is_some())?;
            let active = AtomicUsize::new(0);
            let peak = AtomicUsize::new(0);
            let mut host_prepare_sum_s = 0.0;
            let mut upload_sum_s = 0.0;
            enum PreparedExpert {
                Original(NativeExpertArena),
                Mapped(ExpertMmapLayer),
            }
            let mut stats = super::pro_host_prefetch::ordered_prefetch(
                &selected,
                threads,
                |layer| {
                    let start = Instant::now();
                    let host = if verified_mmap.is_some() {
                        PreparedExpert::Mapped(self.prepare_mmap_expert_layer(layer, rank)?)
                    } else {
                        PreparedExpert::Original(
                            NativeExpertArena::build_prefix_merged(&self.checkpoint, &layer_prefix(layer), &local)?
                        )
                    };
                    let host_s = start.elapsed().as_secs_f64();
                    ig_kernels::set_device(device)?;
                    let start = Instant::now();
                    let count = active.fetch_add(1, Ordering::AcqRel) + 1;
                    peak.fetch_max(count, Ordering::AcqRel);
                    let uploaded = match host {
                        PreparedExpert::Original(host) => upload_expert_layer(layer, rank, host),
                        PreparedExpert::Mapped(mapped) => {
                            // The receipt verified the already-open shard descriptors.
                            unsafe { self.upload_mmap_expert_layer(layer, rank, mapped) }
                                .map(|(resident, _)| resident)
                        }
                    };
                    active.fetch_sub(1, Ordering::AcqRel);
                    let upload_s = start.elapsed().as_secs_f64();
                    Ok((uploaded?, host_s, upload_s))
                },
                |layer, (device_layer, host_s, upload_s)| {
                    host_prepare_sum_s += host_s;
                    upload_sum_s += upload_s;
                    consume(layer, device_layer)
                },
            )?;
            stats.parallel_device_upload = Some(super::pro_host_prefetch::ProExpertUploadStats {
                device,
                max_parallel_upload_tasks: peak.load(Ordering::Acquire),
                host_prepare_sum_s,
                upload_sum_s,
                weight_source: verified_mmap.is_some().then_some("official_mmap"),
            });
            stats
        } else {
            self.visit_host_expert_layers(rank, &selected, threads, |layer, host| {
                consume(layer, upload_expert_layer(layer, rank, host)?)
            })?
        };
        if std::env::var("IG_PRO_LOAD_TRACE").as_deref() == Ok("1") {
            eprintln!(
                "PRO_LOAD_PIPELINE {}",
                serde_json::json!({"rank":rank.rank(),"kind":"experts","stats":load_pipeline})
            );
        }
        if uploaded_bytes != plan.device_bytes {
            return Err("Pro device allocation total differs from the rank plan".into());
        }
        Ok(ProDeviceWeights {
            dense,
            experts,
            plan,
            device,
            uploaded_bytes,
            load_pipeline,
            source: Arc::clone(self),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_fixture() -> ProCheckpoint {
        checkpoint_fixture([
            (
                "embed.weight",
                "BF16",
                vec![2, 2],
                vec![0, 128, 255, 127, 128, 63, 1, 0],
            ),
            (
                "layers.0.attn.wq_a.weight",
                "F8_E4M3",
                vec![128, 256],
                (0..32768).map(|x| (x % 256) as u8).collect(),
            ),
            (
                "layers.0.attn.wq_a.scale",
                "F8_E8M0",
                vec![1, 2],
                vec![0, 255],
            ),
            (
                "layers.0.ffn.experts.0.w1.weight",
                "I8",
                vec![4, 32],
                (0..128).map(|x| (x * 17) as u8).collect(),
            ),
            (
                "layers.0.ffn.experts.0.w1.scale",
                "F8_E8M0",
                vec![4, 2],
                vec![0, 1, 126, 127, 128, 129, 254, 255],
            ),
            (
                "layers.0.ffn.experts.48.w1.weight",
                "I8",
                vec![4, 32],
                vec![0xa5; 128],
            ),
            (
                "layers.0.ffn.experts.48.w1.scale",
                "F8_E8M0",
                vec![4, 2],
                vec![127; 8],
            ),
        ])
    }

    fn checkpoint_fixture<'a>(
        rows: impl IntoIterator<Item = (&'a str, &'a str, Vec<u64>, Vec<u8>)>,
    ) -> ProCheckpoint {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "dsv4-pro-bytes-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        let mut header = serde_json::Map::new();
        let mut map = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in rows {
            let start = payload.len();
            payload.extend(bytes);
            header.insert(name.to_string(), serde_json::json!({"dtype":dtype,"shape":shape,"data_offsets":[start,payload.len()]}));
            map.insert(name.to_string(), serde_json::json!("test.safetensors"));
        }
        let json = serde_json::to_vec(&header).unwrap();
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend(json);
        file.extend(&payload);
        std::fs::write(root.join("test.safetensors"), file).unwrap();
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(
                &serde_json::json!({"metadata":{"total_size":payload.len()},"weight_map":map}),
            )
            .unwrap(),
        )
        .unwrap();
        let checkpoint = NativeCheckpoint::open(&root).unwrap();
        validate_regions(&checkpoint).unwrap();
        // The synthetic payload tests reader mechanics only. Public open still
        // requires the complete official Pro catalog and never accepts this.
        ProCheckpoint {
            config: ProConfig::from_json(config()).unwrap(),
            root,
            checkpoint,
            nextn: false,
        }
    }

    #[test]
    fn fused_wqkv_checkpoint_preserves_q_first_weight_and_scale_blocks() {
        let weight = |rows, tag| {
            (0..rows * 7168)
                .map(|index| tag | ((index / 7168 * 7 + index % 7168) % 127) as u8)
                .collect::<Vec<_>>()
        };
        let scale = |blocks, tag| {
            (0..blocks * 56)
                .map(|index| tag + ((index / 56 * 11 + index % 56) % 60) as u8)
                .collect::<Vec<_>>()
        };
        let qw = weight(1536, 0);
        let kvw = weight(512, 128);
        let qs = scale(12, 60);
        let kvs = scale(4, 120);
        let rows = [
            ("layers.0.attn.wq_a.weight", "F8_E4M3", vec![1536, 7168], qw.clone()),
            ("layers.0.attn.wq_a.scale", "F8_E8M0", vec![12, 56], qs.clone()),
            ("layers.0.attn.wkv.weight", "F8_E4M3", vec![512, 7168], kvw.clone()),
            ("layers.0.attn.wkv.scale", "F8_E8M0", vec![4, 56], kvs.clone()),
        ];
        let checkpoint = checkpoint_fixture(rows.iter().cloned());
        assert!(checkpoint.read_fused_wqkv(61).is_err());
        assert!(checkpoint.read_fused_wqkv(1).is_err());
        let ProHostTensor::Fp8(fused) = checkpoint.read_fused_wqkv(0).unwrap() else {
            panic!("expected a fused FP8 tensor");
        };
        assert_eq!((fused.rows, fused.cols, fused.sf_k, fused.tma_mn, fused.packed_sf_k),
                   (2048, 7168, 56, 2048, 14));
        assert_eq!(&fused.weight[..qw.len()], qw);
        assert_eq!(&fused.weight[qw.len()..], kvw);
        assert_eq!(fused.sf_bytes_len(), 114688);

        // Independent block-address oracle with the original two E8M0 slabs.
        let expected_scales = [qs.as_slice(), kvs.as_slice()].concat();
        for row in 0..2048 {
            for k in 0..56 {
                let word = fused.sf_packed[k / 4 * 2048 + row];
                assert_eq!((word >> (8 * (k % 4))) as u8, expected_scales[row / 128 * 56 + k]);
            }
        }
        std::fs::remove_dir_all(checkpoint.root).unwrap();

        let mut bad = rows;
        bad[3].3[0] = 255;
        let checkpoint = checkpoint_fixture(bad);
        assert!(checkpoint.read_fused_wqkv(0).err().unwrap().to_string().contains("E8M0"));
        std::fs::remove_dir_all(checkpoint.root).unwrap();
    }

    #[test]
    fn woa_fp8_producer_preserves_group_banks_and_matches_deepgemm_words() {
        use ProWoaFp8 as Woa;

        let root = std::env::temp_dir().join(format!("dsv4-pro-woa-producer-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let mut header = serde_json::Map::new();
        let weight_name = "layers.7.attn.wo_a.weight";
        let scale_name = "layers.7.attn.wo_a.scale";
        let groups = 16;
        let rows = 1024;
        let cols = 4096;
        let scale = |group: usize, tile: usize, k: usize| ((group * 17 + tile * 7 + k) % 255) as u8;
        let raw: Vec<u8> = (0..groups)
            .flat_map(|group| (0..8).flat_map(move |tile| (0..32).map(move |k| scale(group, tile, k))))
            .collect();
        assert_eq!(raw.len(), 4096);
        // Put the scale before the weight, as distinct file regions. The
        // official files can shard the siblings separately as well.
        header.insert(scale_name.into(), serde_json::json!({
            "dtype": "F8_E8M0", "shape": [128,32], "data_offsets": [0,raw.len()],
        }));
        header.insert(weight_name.into(), serde_json::json!({
            "dtype": "F8_E4M3", "shape": [16384,4096],
            "data_offsets": [raw.len(),raw.len()+Woa::WEIGHT_BYTES],
        }));
        let encoded = serde_json::to_vec(&header).unwrap();
        let mut shard = std::fs::File::create(root.join("woa.safetensors")).unwrap();
        std::io::Write::write_all(&mut shard, &(encoded.len() as u64).to_le_bytes()).unwrap();
        std::io::Write::write_all(&mut shard, &encoded).unwrap();
        std::io::Write::write_all(&mut shard, &raw).unwrap();
        // Include negative and signed-zero FP8 codes. Every row and bank
        // has a deterministic pattern with no E4M3 NaN byte.
        let pattern = |group: usize, row: usize, col: usize| {
            let sign = ((group + row + col) & 1) as u8 * 128;
            sign | ((group * 19 + row * 5 + col) % 127) as u8
        };
        let mut reference_hash = ring::digest::Context::new(&ring::digest::SHA256);
        let mut row_bytes = vec![0u8; cols];
        for group in 0..groups {
            for row in 0..rows {
                for (col, byte) in row_bytes.iter_mut().enumerate() {
                    *byte = pattern(group, row, col);
                }
                reference_hash.update(&row_bytes);
                std::io::Write::write_all(&mut shard, &row_bytes).unwrap();
            }
        }
        drop(shard);
        let index = serde_json::json!({
            "metadata":{"total_size":raw.len()+Woa::WEIGHT_BYTES},
            "weight_map":{(weight_name):"woa.safetensors",(scale_name):"woa.safetensors"}
        });
        std::fs::write(root.join("model.safetensors.index.json"), index.to_string()).unwrap();
        let checkpoint = NativeCheckpoint::open(&root).unwrap();
        validate_regions(&checkpoint).unwrap();
        let source = ProCheckpoint {
            config: ProConfig::from_json(config()).unwrap(),
            root: root.clone(),
            checkpoint,
            nextn: false,
        };
        let actual = source.read_woa_fp8(7).unwrap();
        assert_eq!(actual.weight.len(), 16 * 1024 * 4096);
        assert_eq!(ring::digest::digest(&ring::digest::SHA256, &actual.weight).as_ref(),
                   reference_hash.finish().as_ref());
        assert_eq!(Woa::SCALE_SHAPE, [16, 1024, 8]);
        assert_eq!(Woa::SCALE_STRIDES, [8192, 1, 1024]);

        // Independent equivalent of SGLang's DeepGEMM SM100 B transform:
        // [g,n/128,k/128] exponent -> FP32 -> select floor(n/128) ->
        // extract bits 23..30 -> pack four K bytes -> physical [g,p,n].
        let as_f32 = |exponent| f32::from_bits(if exponent == 0 {
            0x00400000
        } else {
            u32::from(exponent) << 23
        });
        let mut expected = Vec::new();
        for group in 0..groups {
            for packed_k in 0..8 {
                for row in 0..rows {
                    let word = std::array::from_fn(|lane| {
                        let exponent = scale(group, row / 128, packed_k * 4 + lane);
                        (as_f32(exponent).to_bits() >> 23) as u8
                    });
                    expected.push(u32::from_le_bytes(word));
                }
            }
        }
        assert_eq!(actual.sf_packed.len() * 4, 524288);
        assert_eq!(actual.sf_packed, expected);
        // Flattened dense layout has the same byte count but the wrong
        // group offset. Check a nonzero group's first packed K word.
        let dense = super::super::pack_ue8m0_mn_major(&raw, groups * rows, 32, 128).unwrap();
        assert_ne!(actual.sf_packed[8192], dense[8192]);
        assert!(source.read_woa_fp8(61).is_err());
        assert!(source.read_woa_fp8(8).is_err());
        let mut invalid = raw;
        assert!(Woa::pack_scales(&invalid[..4095]).is_err());
        invalid[127] = 255;
        assert!(Woa::pack_scales(&invalid).is_err());
        std::fs::remove_file(root.join("woa.safetensors")).unwrap();
        std::fs::remove_file(root.join("model.safetensors.index.json")).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn payload_preserves_bf16_fp8_mxfp4_and_exponent_bits() {
        let source = byte_fixture();
        let rank = ProRank::new(0, 8).unwrap();
        let host = source.read(rank, "embed.weight").unwrap();
        assert_eq!(host.weight_bytes(), &[0, 128, 255, 127, 128, 63, 1, 0]);
        for name in [
            "layers.0.attn.wq_a.weight",
            "layers.0.ffn.experts.0.w1.weight",
        ] {
            let host = source.read(rank, name).unwrap();
            assert_eq!(host.weight_bytes(), source.checkpoint.read(name).unwrap());
            let (packed, rows, sf_k, gran) = match host {
                ProHostTensor::Fp8(t) => (t.sf_packed, t.rows, t.sf_k, 128),
                ProHostTensor::Mxfp4(t) => (t.sf_packed, t.rows, t.sf_k, 1),
                _ => panic!("expected native quantized weights"),
            };
            let unpacked = super::super::unpack_ue8m0_mn_major(&packed, rows, sf_k).unwrap();
            let raw = source
                .checkpoint
                .read(&super::super::weight_scale_sibling(name).unwrap())
                .unwrap();
            for row in 0..rows {
                assert_eq!(
                    &unpacked[row * sf_k..(row + 1) * sf_k],
                    &raw[(row / gran) * sf_k..(row / gran + 1) * sf_k]
                );
            }
            let mut corrupted = packed;
            corrupted[0] ^= 1;
            assert_ne!(
                unpacked,
                super::super::unpack_ue8m0_mn_major(&corrupted, rows, sf_k).unwrap()
            );
        }
        std::fs::remove_dir_all(source.root()).unwrap();
    }

    #[test]
    fn foreign_expert_is_rejected_before_payload_io() {
        let source = byte_fixture();
        std::fs::OpenOptions::new()
            .write(true)
            .open(source.root.join("test.safetensors"))
            .unwrap()
            .set_len(8)
            .unwrap();
        let error = source
            .read(
                ProRank::new(0, 8).unwrap(),
                "layers.0.ffn.experts.48.w1.weight",
            )
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("does not own"), "{error}");
        assert!(source
            .read(
                ProRank::new(1, 8).unwrap(),
                "layers.0.ffn.experts.48.w1.weight"
            )
            .is_err());
        std::fs::remove_dir_all(source.root()).unwrap();
    }

    #[test]
    fn duplicate_keys_and_overlapping_regions_fail() {
        check_unique_json(br#"{"metadata":{"total_size":1},"weight_map":{"a":"x"}}"#).unwrap();
        for json in [
            br#"{"a":1,"a":2}"#.as_slice(),
            br#"{"weight_map":{"a":"x","a":"y"}}"#,
        ] {
            assert!(check_unique_json(json)
                .unwrap_err()
                .to_string()
                .contains("duplicate Pro JSON key"));
        }
        let mut source = byte_fixture();
        source
            .checkpoint
            .tensors
            .get_mut("embed.weight")
            .unwrap()
            .1
            .data_offsets = (1, 9);
        assert!(validate_regions(&source.checkpoint).is_err());
        std::fs::remove_dir_all(source.root()).unwrap();
    }

    fn config() -> Value {
        serde_json::from_str(include_str!("../../tests/fixtures/pro-config.json")).unwrap()
    }


    #[test]
    fn profile_accepts_actual_pro_and_rejects_flash_geometry() {
        assert_eq!(ProConfig::from_json(config()).unwrap().q_rank, 1536);
        for (key, bad) in [
            ("hidden_size", 4096),
            ("num_hidden_layers", 43),
            ("n_routed_experts", 256),
        ] {
            let mut value = config();
            value[key] = serde_json::json!(bad);
            assert!(ProConfig::from_json(value)
                .unwrap_err()
                .to_string()
                .contains("geometry mismatch"));
        }
    }

    #[test]
    fn profile_refuses_precision_and_compression_drift() {
        let mut value = config();
        value["quantization_config"]["scale_fmt"] = serde_json::json!("fp32");
        assert!(ProConfig::from_json(value).is_err());
        let mut value = config();
        value["compress_ratios"] = serde_json::json!([4, 128]);
        assert!(ProConfig::from_json(value).is_err());
        let mut value = config();
        value["q_lora_rank"] = serde_json::json!(1u64 << 40);
        assert!(ProConfig::from_json(value).is_err());
    }

    #[test]
    fn ownership_is_a_disjoint_cover_and_invalid_ranks_fail() {
        let mut owners = vec![0; PRO_EXPERTS];
        for rank in 0..8 {
            let rank = ProRank::new(rank, 8).unwrap();
            assert_eq!(rank.end_expert() - rank.first_expert(), 48);
            for (expert, count) in owners.iter_mut().enumerate() {
                if rank.owns(expert) {
                    *count += 1;
                }
            }
        }
        assert!(owners.iter().all(|count| *count == 1));
        assert!(ProRank::new(8, 8).is_err());
        assert!(ProRank::new(0, 1).is_err());
        assert!(tensor_expert("layers.0.ffn.experts.384.w1.weight").is_err());
        assert!(tensor_layer("layers.61.attn.wq_a.weight").is_err());
    }

    #[test]
    fn mmap_receipt_binds_the_open_shard_identity_and_digest() {
        let mut source = byte_fixture();
        let file = &source.checkpoint.files[0];
        let meta = file.metadata().unwrap();
        let manifest = serde_json::json!({
            "schema": 1,
            "status": "VERIFIED_PRO_CHECKPOINT_OVERLAY",
            "checkpoint_path": source.root,
            "shard_count": 1,
            "shards": [{
                "name": source.checkpoint.shard_names[0],
                "device": meta.dev(),
                "inode": meta.ino(),
                "size": meta.len(),
                "mtime_ns": meta.mtime() * 1_000_000_000 + meta.mtime_nsec(),
            }],
        });
        let data = serde_json::to_vec(&manifest).unwrap();
        let digest = sha256_hex(&data);
        let parsed = ExpertMmapReceipt::from_bytes(&source.root, &data, &digest).unwrap();
        parsed.check(&source.checkpoint).unwrap();
        assert!(ExpertMmapReceipt::from_bytes(&source.root, &data, &"0".repeat(64)).is_err());
        assert!(ExpertMmapReceipt::from_bytes(Path::new("/wrong"), &data, &digest).is_err());
        let mut duplicate = manifest;
        let shard = duplicate["shards"][0].clone();
        duplicate["shards"].as_array_mut().unwrap().push(shard);
        duplicate["shard_count"] = serde_json::json!(2);
        let duplicate = serde_json::to_vec(&duplicate).unwrap();
        let duplicate = ExpertMmapReceipt::from_bytes(
            &source.root, &duplicate, &sha256_hex(&duplicate)
        ).unwrap();
        assert!(duplicate.check(&source.checkpoint).is_err());

        let original = source.root.join(&source.checkpoint.shard_names[0]);
        let replacement = source.root.join("replacement.safetensors");
        std::fs::copy(&original, &replacement).unwrap();
        std::fs::rename(&replacement, &original).unwrap();
        // The loader still owns the verified file despite a pathname replacement.
        parsed.check(&source.checkpoint).unwrap();
        source.checkpoint.files[0] = std::fs::File::open(original).unwrap();
        assert!(parsed.check(&source.checkpoint).is_err());
        std::fs::remove_dir_all(source.root).unwrap();
    }

    #[test]
    fn mmap_copy_offsets_cover_exact_w13_and_w2_expert_images() {
        let gate = GATE_ROWS * GATE_COLS;
        let down = DOWN_ROWS * DOWN_COLS;
        assert_eq!(gate, 11_010_048);
        assert_eq!(down, 11_010_048);
        assert_eq!(MMAP_ROLES.map(|(name, _, _)| name), ["w1", "w3", "w2"]);
        for local in 0..PRO_LOCAL_EXPERTS {
            assert_eq!(mmap_weight_offset(local, 0), (2 * local) * gate);
            assert_eq!(mmap_weight_offset(local, 1), (2 * local + 1) * gate);
            assert_eq!(mmap_weight_offset(local, 2), local * down);
        }
        assert_eq!(PRO_LOCAL_EXPERTS * (2 * gate + down), 1_585_446_912);
        assert_eq!(PRO_LOCAL_EXPERTS * (2 * gate + down) * 17 / 16, 1_684_537_344);
    }

    #[test]
    fn budget_reserve_and_overflow_fail_before_allocation() {
        pro_check_budget(80, 100, 20).unwrap();
        assert!(pro_check_budget(81, 100, 20).is_err());
        assert!(pro_check_budget(u64::MAX, u64::MAX, 1).is_err());
        assert!(checked_bytes(&[u64::MAX, 2], 1).is_err());
    }

    /// The c16 chat incident shape: the pool leaves free just above the
    /// reserve, a serving-time allocation dips under it, and the allocation
    /// itself succeeds. The worker carries on and the dip is counted; the same
    /// shortfall at startup still refuses.
    #[test]
    fn a_serving_dip_is_counted_and_the_worker_continues() {
        let (reserve, free) = (16_642_998_272u64, 16_688_742_400u64);
        let required = 67_110_912u64;
        assert!(pro_operator_budget(required, free, reserve, false, "test").is_err());
        let before = pro_hbm_serving::dips();
        let mut allocate = || -> Result<Vec<u8>> { Ok(vec![0; 16]) };
        let continued = pro_operator_budget(required, free, reserve, true, "test").and_then(|()| allocate());
        assert!(continued.is_ok());
        assert_eq!(pro_hbm_serving::dips(), before + 1);
        // Within the budget nothing is recorded; overflow stays an error.
        pro_operator_budget(1 << 20, free, reserve, true, "test").unwrap();
        assert_eq!(pro_hbm_serving::dips(), before + 1);
        assert!(pro_operator_budget(u64::MAX, u64::MAX, 1, true, "test").is_err());
    }
}

fn validate_host_load_layers(layers: &[usize], threads: usize) -> Result<()> {
    if layers.is_empty()
        || !(1..=8).contains(&threads)
        || layers.iter().any(|&layer| layer > PRO_NEXTN_LAYER)
        || layers.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err("Pro host loader needs unique ascending layers in 0..=61 (61 is NextN) and 1..8 workers".into());
    }
    Ok(())
}

fn check_host_load_budget(arena_bytes: u64, workers: usize, available: u64) -> Result<()> {
    let peak = arena_bytes
        .checked_mul((3 * workers + 2) as u64)
        .and_then(|bytes| bytes.checked_mul(PRO_WORLD as u64))
        .and_then(|bytes| bytes.checked_add((16u64 << 30) * PRO_WORLD as u64))
        .ok_or("Pro host loader staging budget overflows")?;
    if peak > available / 2 {
        return Err(format!(
            "Pro host loader staging estimate{peak} exceeds half of MemAvailable{available}"
        )
        .into());
    }
    Ok(())
}

fn host_images_equal(a: &NativeExpertArena, b: &NativeExpertArena) -> bool {
    [
        a.n_local,
        a.gate_rows,
        a.gate_cols_packed,
        a.gate_sf_k,
        a.gate_packed_sf_k,
        a.gate_tma_mn,
        a.down_rows,
        a.down_cols_packed,
        a.down_sf_k,
        a.down_packed_sf_k,
        a.down_tma_mn,
    ] == [
        b.n_local,
        b.gate_rows,
        b.gate_cols_packed,
        b.gate_sf_k,
        b.gate_packed_sf_k,
        b.gate_tma_mn,
        b.down_rows,
        b.down_cols_packed,
        b.down_sf_k,
        b.down_packed_sf_k,
        b.down_tma_mn,
    ] && a.gate == b.gate
        && a.up == b.up
        && a.down == b.down
        && a.gate_sf == b.gate_sf
        && a.up_sf == b.up_sf
        && a.down_sf == b.down_sf
        && a.merged_gate_up == b.merged_gate_up
        && a.merged_gate_up_sf == b.merged_gate_up_sf
}

#[cfg(test)]
mod parallel_load_boundary_tests {
    use super::*;
    fn image() -> NativeExpertArena {
        NativeExpertArena {
            n_local: 1,
            gate: Vec::new(),
            up: Vec::new(),
            down: vec![5; 64],
            gate_sf: Vec::new(),
            up_sf: Vec::new(),
            down_sf: vec![0x7f807e7d; 4],
            gate_rows: 4,
            gate_cols_packed: 8,
            gate_sf_k: 1,
            gate_packed_sf_k: 1,
            gate_tma_mn: 4,
            down_rows: 8,
            down_cols_packed: 8,
            down_sf_k: 1,
            down_packed_sf_k: 1,
            down_tma_mn: 8,
            merged_gate_up: Some(vec![3; 64]),
            merged_gate_up_sf: Some(vec![0x807e7d7c; 8]),
        }
    }
    #[test]
    fn host_image_comparator_rejects_weight_scale_and_geometry_corruption() {
        let original = image();
        assert!(host_images_equal(&original, &image()));
        let mut broken = image();
        broken.down[17] ^= 1;
        assert!(!host_images_equal(&original, &broken));
        let mut broken = image();
        broken.merged_gate_up_sf.as_mut().unwrap()[2] ^= 1;
        assert!(!host_images_equal(&original, &broken));
        let mut broken = image();
        broken.gate_rows += 1;
        assert!(!host_images_equal(&original, &broken));
    }
    #[test]
    fn layers_and_staging_budget_fail_before_payload_reads() {
        for layers in [vec![], vec![0, 0], vec![1, 0], vec![62], vec![usize::MAX]] {
            assert!(validate_host_load_layers(&layers, 4).is_err());
        }
        assert!(validate_host_load_layers(&[0, 60], 8).is_ok());
        assert!(validate_host_load_layers(&[0, 61], 8).is_ok());
        assert!(validate_host_load_layers(&[0], 0).is_err());
        assert!(check_host_load_budget(2u64 << 30, 8, 2u64 << 40).is_ok());
        assert!(check_host_load_budget(2u64 << 30, 8, 128u64 << 30).is_err());
        assert!(check_host_load_budget(u64::MAX, 8, u64::MAX).is_err());
        fn thread_safe<T: Send + Sync>() {}
        thread_safe::<ProCheckpoint>();
        thread_safe::<NativeCheckpoint>();
        thread_safe::<NativeExpertArena>();
    }
}

#[cfg(test)]
mod r3_placement_tests {
    use super::*;

    fn file(physical: &[Vec<u16>]) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({"schema": 1, "experts": 384, "local": 48, "physical": physical})).unwrap()
    }

    #[test]
    fn placement_slots_and_remap_table_agree() {
        // Layer l rotates every expert by 7 * l + 1 positions (a permutation).
        let physical: Vec<Vec<u16>> = (0..ProExpertPlacement::LAYERS)
            .map(|l| (0..PRO_EXPERTS).map(|e| ((e + 7 * l + 1) % PRO_EXPERTS) as u16).collect())
            .collect();
        let placement = ProExpertPlacement::parse(&file(&physical)).unwrap();
        let table = placement.remap_table(64);
        for layer in 0..ProExpertPlacement::LAYERS {
            for rank in 0..8 {
                let experts = placement.rank_experts(ProRank::new(rank, 8).unwrap(), layer);
                for (slot, &logical) in experts.iter().enumerate() {
                    assert_eq!(table[layer * PRO_EXPERTS + logical] as usize, rank * PRO_LOCAL_EXPERTS + slot);
                }
            }
        }
        // Layers past NextN keep the identity.
        assert!((0..PRO_EXPERTS).all(|e| table[63 * PRO_EXPERTS + e] as usize == e));
    }

    /// `IG_PRO_R3_PLACEMENT_CHECK=<file>`: the file a recipe is about to use parses and gives
    /// every rank 48 distinct experts per layer (CPU check before a GPU run; a no-op otherwise).
    #[test]
    fn placement_file_from_env_parses() {
        let Some(path) = std::env::var_os("IG_PRO_R3_PLACEMENT_CHECK") else { return };
        let placement = ProExpertPlacement::parse(&std::fs::read(path).unwrap()).unwrap();
        for layer in 0..ProExpertPlacement::LAYERS {
            let mut seen = vec![false; PRO_EXPERTS];
            for rank in 0..8 {
                for logical in placement.rank_experts(ProRank::new(rank, 8).unwrap(), layer) {
                    assert!(!std::mem::replace(&mut seen[logical], true));
                }
            }
            assert!(seen.into_iter().all(|v| v));
        }
    }

    #[test]
    fn placement_rejects_a_non_permutation() {
        let mut physical: Vec<Vec<u16>> =
            (0..ProExpertPlacement::LAYERS).map(|_| (0..PRO_EXPERTS as u16).collect()).collect();
        physical[5][10] = 11;
        assert!(ProExpertPlacement::parse(&file(&physical)).is_err());
    }
}
