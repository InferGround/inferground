//! DFly2's draft weights: the checkpoint's `model.dfly_layers.*` tensors (130 entries, all in the
//! last shard of the official checkpoint), which the main load plan skips
//! (`weights::registry::skipped_family`), read straight from their shard, checked against the table
//! below and handed to the owners the draft forward runs on:
//!
//! - dense banks (`r5_native_dense`, every one an FP8 pack): draft layer i at key 78 + i
//!   (`QkvA` = q_a ++ kv_a, `QueryB`, `AttentionGate`, `AttentionOut`, `DenseGate`, `DenseUp`,
//!   `Down`), the shared key 83 (`Fusion` = `mtp_fusion.eh_proj`, the checkpoint's BF16 cast to FP8
//!   at load; `CorrectionGate`, `CorrectionUp`, `CorrectionDown`). The checkpoint's FP8 weights and
//!   their F32 block scales go through the same pack as the target's (requantised to UE8M0);
//! - the absorbed projection bank (`r5_native_mla::projection::Bank::open_layers` with
//!   [`DFLY_BANK_LAYERS`] banks): each draft layer's `kv_b_proj`, FP8, dequantised to BF16 first
//!   ([`DflyCheckpoint::kv_b_device`]);
//! - the norm runtime (`r5_native_qkv_norm::Runtime::attach_dfly_layers`): q_a, kv_a, input and
//!   post-attention norms as weight sets 78 to 82;
//! - the packed decoder's sinks (`attention_sinks::load_with_dfly`): draft layer i at row 78 + i;
//! - [`DflyWeights`] itself: the six shared BF16 vectors (`enorm`, `hnorm`, the fusion `gate`,
//!   `hidden_norm`, `embed_norm`, `final_norm`).
//!
//! The order at startup (all of it before the free-memory check, so the startup bound measures it):
//! 1. [`DflyCheckpoint::open`] (host only: the index, the shard header and the configuration checked);
//! 2. `Bank::open_layers(.., DFLY_BANK_LAYERS, |layer| ..)` with the trunk's BF16 `kv_b_proj` for
//!    layers below 78 and [`DflyCheckpoint::kv_b_device`] for 78 to 82;
//! 3. after the target's dense banks are packed and the norm runtime is open (trunk only):
//!    [`DflyWeights::open`], before the torch cache is returned;
//! 4. the decoder's sinks from `attention_sinks::load_with_dfly` instead of `attention_sinks::load`.
//!
//! The draft model's numbers ([`DFLY_WEIGHT_BYTES`], [`DFLY_WORKSPACE_RESERVE`]) size the KV pool
//! with DFly2 on (`serve_launch::B200X8_DFLY_RESIDENT_TOKENS`) and the startup bound
//! (`capacity::cache_upper_bound`).
use super::r5_native_qkv_norm::Runtime as NormRuntime;
use super::sync_kernel_writes;
use crate::r5_native_dense::{Input, Role, Runtime as Dense};
use crate::weights::safetensors::{Dtype, Shard, load_index, read_shard_header, read_tensor_bytes};
use crate::{Error, Result};
use hy4f_kernels::host::{DeviceBuf, Stream, current_device_index};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

/// Draft layers.
pub(crate) const DFLY_LAYERS: usize = 5;
/// The most drafts per request and step (K) DFly2 runs: a launch takes K from 1 to this
/// (`capacity::Options::mtp_drafts`, hy4f-serve `[scheduler] speculative_drafts`), and a draft block is
/// K + 1 rows per request. What is sized once for every K (the KV pool, the startup bound's workspace
/// reserve, the draft index width) is sized for this one ([`DFLY_BLOCK_ROWS`]).
pub(crate) const DFLY_DRAFTS: usize = 5;
/// The dense, projection, norm and sink key of draft layer i: 42 + i.
pub(crate) const DFLY_FIRST_KEY: u16 = 42;
/// The dense key of the fusion and correction projections.
pub(crate) const DFLY_SHARED_KEY: u16 = 47;
/// The target layer whose KV cache and top-k draft layer i uses.
pub(crate) const DFLY_KV_LAYERS: [u16; 5] = [25, 29, 33, 37, 41];
/// The mask token of a draft block's rows after the first.
pub(crate) const DFLY_MASK_TOKEN: u32 = 120_009;
/// Columns of a draft row's sparse attention indices: 2048 history and 128 block columns.
pub(crate) const DFLY_INDEX_WIDTH: usize = 2176;
/// Rows of one request's largest draft block (K = [`DFLY_DRAFTS`]): the bonus token and the K mask
/// tokens.
pub(crate) const DFLY_BLOCK_ROWS: usize = DFLY_DRAFTS + 1;
/// What DFly2 allocates after the startup check, reserved in the startup bound and the DFly2 pool:
/// (1) the draft step's own workspace at 192 head rows and 32 requests per rank
/// (`capacity::dfly::workspace_bytes`, 42,183,552 B: the top-k snapshots and draft index rows, the
/// draft NN's rows and logits, the draft reduction's allowance); (2) the sampler's growth with
/// DFly2's output rows: `capacity_sampler::Sampler::new` takes `Options::output_rows` (192 with
/// DFly2) at the first sampled request, while `capacity::lazy_bytes` counts 32, so its four
/// `[rows, VOCAB]` F32 planes grow by 160 rows (309,329,920 B), with 4 MiB for its per-row buffers.
/// 355,707,776 B, rounded up to whole MiB: 340 MiB; plus 16 MiB for the allocation rounding of the
/// small DFly2 allocations, which the first vision-on start measured: its ready margin was 123,314,172 B
/// against the 128 MiB target with 340 MiB. 356 MiB.
pub(crate) const DFLY_WORKSPACE_RESERVE: u64 = 356 << 20;
/// The checkpoint name prefix of every DFly2 tensor.
pub(crate) const DFLY_PREFIX: &str = "model.dfly_layers.";
/// Entries of the DFly2 family in the checkpoint index (117 in Hy4f: 5 layers x 21 + 12 shared).
pub(crate) const DFLY_ENTRIES: usize = 117;
/// The projection banks with DFly2 on: the trunk's 78 and the draft layers' 5.
pub(crate) const DFLY_BANK_LAYERS: usize = crate::r5_native_mla::projection::DFLY_BANK_LAYERS;

const HIDDEN: u64 = crate::hy4f_contract::HIDDEN as u64;
const _: () = {
    use crate::hy4f_contract as c;
    assert!(DFLY_FIRST_KEY as u32 == c::LAYERS && DFLY_SHARED_KEY == DFLY_FIRST_KEY + DFLY_LAYERS as u16);
    assert!(DFLY_INDEX_WIDTH == c::INDEX_TOPK as usize + 128);
    assert!(DFLY_DRAFTS <= crate::serving_batch::MAX_MTP_DRAFTS);
    assert!(DFLY_BANK_LAYERS == c::LAYERS as usize + DFLY_LAYERS);
    let mut i = 0;
    while i < DFLY_LAYERS {
        assert!(crate::weights::full_indexer_layer(DFLY_KV_LAYERS[i]) && (DFLY_KV_LAYERS[i] as u32) < c::LAYERS);
        i += 1;
    }
};

/// The BF16 vectors of the draft layers the norm runtime takes (`q_a_layernorm` [2048],
/// `kv_a_layernorm` [512], `input_layernorm` and `post_attention_layernorm` [6144]), per layer in
/// that order, contiguous in one allocation: 29,696 B a layer.
pub(crate) const DFLY_NORM_BYTES: u64 = DFLY_LAYERS as u64
    * (crate::hy4f_contract::Q_LORA_RANK as u64 + crate::hy4f_contract::KV_LORA_RANK as u64 + 2 * HIDDEN)
    * 2;
/// The six shared BF16 vectors + 5 draft `post_proj_norm` vectors [3072] ([`DflyWeights`]), one allocation.
pub(crate) const DFLY_SHARED_VECTOR_BYTES: u64 = (6 + DFLY_LAYERS as u64) * HIDDEN * 2;
/// The draft layers' sink rows in the decoder's F32 table (5 x 64 x 4 B).
pub(crate) const DFLY_SINK_BYTES: u64 = (DFLY_LAYERS * crate::attention_sinks::HEADS * 4) as u64;
/// The draft layers' absorbed projection banks (BF16 key and value halves for 32 DSA heads).
pub(crate) const DFLY_KV_B_BYTES: u64 =
    (DFLY_LAYERS * crate::r5_native_mla::projection::layer_bank_bytes(crate::hy4f_contract::DSA_HEADS as usize)) as u64;
/// The DFly2 dense banks (`r5_native_dense::dfly_bank_bytes`, FP8 packs with UE8M0 scales).
pub(crate) const DFLY_DENSE_BYTES: u64 = crate::r5_native_dense::dfly_bank_bytes() as u64;
/// Every device byte DFly2's weights add per rank (allocation rounding aside):
/// 3,243,088,896 + 146,800,640 + 148,480 + 73,728 + 1,280 = 3,390,113,024 B.
pub(crate) const DFLY_WEIGHT_BYTES: u64 =
    DFLY_DENSE_BYTES + DFLY_KV_B_BYTES + DFLY_NORM_BYTES + DFLY_SHARED_VECTOR_BYTES + DFLY_SINK_BYTES;
const _: () = assert!(DFLY_WEIGHT_BYTES > 0 && DFLY_WEIGHT_BYTES < 2_000_000_000);

fn error(value: impl std::fmt::Display) -> Error {
    Error::new(format!("capacity-dfly-weights: {value}"))
}

/// A BF16 vector the draft forward reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Vector {
    /// Draft layer i's `self_attn.q_a_layernorm` [2048].
    QaNorm(u8),
    /// Draft layer i's `self_attn.kv_a_layernorm` [512].
    KvaNorm(u8),
    /// Draft layer i's `self_attn.post_proj_norm` [3072] (Hy4f sandwich norm).
    PostProjNorm(u8),
    /// Draft layer i's `input_layernorm` [3072].
    InputNorm(u8),
    /// Draft layer i's `post_attention_layernorm` [3072].
    PostNorm(u8),
    /// `mtp_fusion.enorm` [6144]: the slot-0 embedding's norm.
    Enorm,
    /// `mtp_fusion.hnorm` [6144]: the target hidden's norm.
    Hnorm,
    /// `mtp_fusion.gate` [6144]: the per-channel gate of the fusion's projection.
    FusionGate,
    /// `hidden_correction.hidden_norm` [6144].
    HiddenNorm,
    /// `hidden_correction.embed_norm` [6144].
    EmbedNorm,
    /// `final_norm` [6144].
    FinalNorm,
}

/// How the loader uses one checkpoint tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// An FP8 E4M3 weight `[n, k]` (its F32 block scales `<name>_scale` beside it), packed as part
    /// `part` of `role` at `key` (q_a part 0 and kv_a part 1 of `QkvA`; one part otherwise).
    Fp8 { key: u16, role: Role, part: u8 },
    /// The F32 block scales `[ceil(n / 128), ceil(k / 128)]` of the FP8 weight its name extends.
    Scale,
    /// A BF16 weight cast to FP8 with UE8M0 block scales at load, then packed as part `part` of `role` at `key`.
    Bf16Cast { key: u16, role: Role, part: u8 },
    /// A draft layer's `kv_b_proj`: FP8 with block scales, dequantised to BF16 for the projection
    /// bank at `key`.
    KvB { key: u16 },
    /// A BF16 vector.
    Vector(Vector),
    /// A draft layer's attention sinks, BF16 [64] (`attention_sinks::load_with_dfly`).
    Sink,
    /// Not read: the confidence head.
    Unused,
}

/// One checkpoint tensor of the DFly2 family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub(crate) name: String,
    pub(crate) dtype: Dtype,
    pub(crate) shape: Vec<u64>,
    pub(crate) kind: Kind,
}

impl Entry {
    /// The bytes of the tensor's data.
    pub(crate) fn bytes(&self) -> u64 {
        let elements: u64 = self.shape.iter().product();
        elements * self.dtype.element_size().unwrap_or(0)
    }
}

/// Every DFly2 tensor of the checkpoint (130, in the order the loader reads them): per draft layer
/// i (`model.dfly_layers.{i}.`) the attention's q_a, kv_a, q_b, kv_b, linear_gate and o_proj
/// (FP8 with block scales), its q_a and kv_a norms and sinks (BF16), the dense MLP's gate, up and
/// down (FP8 with block scales) and the input and post-attention norms (BF16); then the shared
/// hidden correction (gate, up, down FP8 with block scales; hidden and embedding norms BF16), the
/// slot-0 fusion (`eh_proj` BF16 [6144, 12288], its two norms and the per-channel `gate`, no
/// `.weight` suffix), the final norm and the unused confidence head.
pub(crate) fn tensor_table() -> Vec<Entry> {
    use crate::hy4f_contract as c;
    let (q_lora, kv_lora, rope) = (u64::from(c::Q_LORA_RANK), u64::from(c::KV_LORA_RANK), u64::from(c::ROPE_DIM));
    let heads = u64::from(c::DSA_HEADS);
    let (nope, value) = (u64::from(c::QK_NOPE_DIM), u64::from(c::V_HEAD_DIM));
    let gate_width = heads * value;
    let inter = u64::from(c::DFLY_INTERMEDIATE);
    let mut table = Vec::with_capacity(DFLY_ENTRIES);
    let fp8_bf16_scale = |table: &mut Vec<Entry>, name: String, n: u64, k: u64, kind: Kind| {
        let scale = format!("{name}_scale_inv");
        table.push(Entry { name, dtype: Dtype::F8E4M3, shape: vec![n, k], kind });
        table.push(Entry { name: scale, dtype: Dtype::BF16, shape: vec![n.div_ceil(128), k.div_ceil(128)], kind: Kind::Scale });
    };
    let bf16 = |table: &mut Vec<Entry>, name: String, shape: Vec<u64>, kind: Kind| {
        table.push(Entry { name, dtype: Dtype::BF16, shape, kind });
    };
    for i in 0..DFLY_LAYERS {
        let key = DFLY_FIRST_KEY + i as u16;
        let layer = i as u8;
        let p = format!("{DFLY_PREFIX}{i}.");
        let a = format!("{p}self_attn.");
        bf16(&mut table, format!("{a}q_a_proj.weight"), vec![q_lora, HIDDEN], Kind::Bf16Cast { key, role: Role::QkvA, part: 0 });
        bf16(&mut table, format!("{a}kv_a_proj_with_mqa.weight"), vec![kv_lora + rope, HIDDEN], Kind::Bf16Cast { key, role: Role::QkvA, part: 1 });
        fp8_bf16_scale(&mut table, format!("{a}q_b_proj.weight"), heads * (nope + rope), q_lora, Kind::Fp8 { key, role: Role::QueryB, part: 0 });
        bf16(&mut table, format!("{a}kv_b_proj.weight"), vec![heads * (nope + value), kv_lora], Kind::KvB { key });
        fp8_bf16_scale(&mut table, format!("{a}linear_gate.weight"), gate_width, HIDDEN, Kind::Fp8 { key, role: Role::AttentionGate, part: 0 });
        fp8_bf16_scale(&mut table, format!("{a}o_proj.weight"), HIDDEN, gate_width, Kind::Fp8 { key, role: Role::AttentionOut, part: 0 });
        bf16(&mut table, format!("{a}post_proj_norm.weight"), vec![HIDDEN], Kind::Vector(Vector::PostProjNorm(layer)));
        bf16(&mut table, format!("{a}q_a_layernorm.weight"), vec![q_lora], Kind::Vector(Vector::QaNorm(layer)));
        bf16(&mut table, format!("{a}kv_a_layernorm.weight"), vec![kv_lora], Kind::Vector(Vector::KvaNorm(layer)));
        bf16(&mut table, crate::attention_sinks::dfly_key(i), vec![heads], Kind::Sink);
        fp8_bf16_scale(&mut table, format!("{p}mlp.gate_proj.weight"), inter, HIDDEN, Kind::Fp8 { key, role: Role::DenseGate, part: 0 });
        fp8_bf16_scale(&mut table, format!("{p}mlp.up_proj.weight"), inter, HIDDEN, Kind::Fp8 { key, role: Role::DenseUp, part: 0 });
        fp8_bf16_scale(&mut table, format!("{p}mlp.down_proj.weight"), HIDDEN, inter, Kind::Fp8 { key, role: Role::Down, part: 0 });
        bf16(&mut table, format!("{p}input_layernorm.weight"), vec![HIDDEN], Kind::Vector(Vector::InputNorm(layer)));
        bf16(&mut table, format!("{p}post_attention_layernorm.weight"), vec![HIDDEN], Kind::Vector(Vector::PostNorm(layer)));
    }
    let key = DFLY_SHARED_KEY;
    let h = format!("{DFLY_PREFIX}hidden_correction.");
    bf16(&mut table, format!("{h}gate_proj.weight"), vec![HIDDEN, 2 * HIDDEN], Kind::Bf16Cast { key, role: Role::CorrectionGate, part: 0 });
    bf16(&mut table, format!("{h}up_proj.weight"), vec![HIDDEN, 2 * HIDDEN], Kind::Bf16Cast { key, role: Role::CorrectionUp, part: 0 });
    bf16(&mut table, format!("{h}down_proj.weight"), vec![HIDDEN, HIDDEN], Kind::Bf16Cast { key, role: Role::CorrectionDown, part: 0 });
    bf16(&mut table, format!("{h}hidden_norm.weight"), vec![HIDDEN], Kind::Vector(Vector::HiddenNorm));
    bf16(&mut table, format!("{h}embed_norm.weight"), vec![HIDDEN], Kind::Vector(Vector::EmbedNorm));
    let f = format!("{DFLY_PREFIX}mtp_fusion.");
    bf16(&mut table, format!("{f}eh_proj.weight"), vec![HIDDEN, 2 * HIDDEN], Kind::Bf16Cast { key, role: Role::Fusion, part: 0 });
    bf16(&mut table, format!("{f}enorm.weight"), vec![HIDDEN], Kind::Vector(Vector::Enorm));
    bf16(&mut table, format!("{f}hnorm.weight"), vec![HIDDEN], Kind::Vector(Vector::Hnorm));
    bf16(&mut table, format!("{f}gate"), vec![HIDDEN], Kind::Vector(Vector::FusionGate));
    bf16(&mut table, format!("{DFLY_PREFIX}final_norm.weight"), vec![HIDDEN], Kind::Vector(Vector::FinalNorm));
    bf16(&mut table, format!("{DFLY_PREFIX}confidence_head.proj.weight"), vec![1, HIDDEN], Kind::Unused);
    bf16(&mut table, format!("{DFLY_PREFIX}confidence_head.proj.bias"), vec![1], Kind::Unused);
    table
}

pub(crate) fn check_config(config: &serde_json::Value) -> Result<()> {
    use serde_json::json;
    let layers: Vec<u64> = DFLY_KV_LAYERS.iter().map(|&layer| u64::from(layer)).collect();
    let required = [
        ("dfly_num_hidden_layers", json!(DFLY_LAYERS)),
        ("dfly_block_size", json!(crate::hy4f_contract::DFLY_BLOCK_SIZE)),
        ("dfly_mask_token_id", json!(DFLY_MASK_TOKEN)),
        ("dfly_target_kv_layers", json!(layers)),
        ("dfly_target_index_layer", json!(layers)),
        ("dfly_target_index_topk", json!(crate::hy4f_contract::INDEX_TOPK)),
        ("dfly_mtp_fusion", json!("slot0")),
        ("dfly_enable_hidden_correction", json!(true)),
    ];
    for (key, want) in required {
        let got = config.get(key).ok_or_else(|| error(format!("config.json has no {key}")))?;
        if *got != want {
            return Err(error(format!("config.json {key} is {got}, DFly2 here needs {want}")));
        }
    }
    // Optional in Hy4f config.json; default to dense / no-iHC / strictly causal when omitted.
    for (key, want) in [
        ("dfly_mlp_type", json!("dense")),
        ("dfly_enable_ihc", json!(false)),
        ("dfly_attn_causal", json!(true)),
    ] {
        if let Some(got) = config.get(key) {
            if *got != want {
                return Err(error(format!("config.json {key} is {got}, DFly2 here needs {want}")));
            }
        }
    }
    if DFLY_BLOCK_ROWS > crate::hy4f_contract::DFLY_BLOCK_SIZE {
        return Err(error("the draft block is longer than the trained one"));
    }
    Ok(())
}

/// Check the checkpoint's DFly2 family against [`tensor_table`]: the index names exactly the table's
/// tensors under [`DFLY_PREFIX`], and each one's shard header declares it with the table's dtype and
/// shape and a data extent of exactly its bytes. `header` reads a shard's header by file name. The
/// result maps every tensor to its shard file.
fn check_family(
    table: &[Entry],
    weight_map: &BTreeMap<String, String>,
    mut header: impl FnMut(&str) -> Result<std::sync::Arc<Shard>>,
) -> Result<BTreeMap<String, String>> {
    let indexed: BTreeMap<&str, &str> = weight_map
        .iter()
        .filter(|(name, _)| name.starts_with(DFLY_PREFIX))
        .map(|(name, shard)| (name.as_str(), shard.as_str()))
        .collect();
    let mut shards = BTreeMap::new();
    for entry in table {
        let shard = indexed
            .get(entry.name.as_str())
            .ok_or_else(|| error(format!("the checkpoint index has no {}", entry.name)))?;
        let declared = header(shard)?;
        let info = declared
            .tensors
            .get(&entry.name)
            .ok_or_else(|| error(format!("{shard} does not declare {}", entry.name)))?;
        if info.dtype != entry.dtype || info.shape != entry.shape {
            return Err(error(format!(
                "{} is {} {:?} in {shard}, the table has {} {:?}",
                entry.name,
                info.dtype.name(),
                info.shape,
                entry.dtype.name(),
                entry.shape
            )));
        }
        if info.data_offsets.1.checked_sub(info.data_offsets.0) != Some(entry.bytes()) {
            return Err(error(format!("{} holds {:?}, not its {} B", entry.name, info.data_offsets, entry.bytes())));
        }
        shards.insert(entry.name.clone(), (*shard).to_owned());
    }
    if indexed.len() != table.len() {
        let extra: Vec<&&str> = indexed.keys().filter(|name| !shards.contains_key(**name)).collect();
        return Err(error(format!("the checkpoint index has DFly2 tensors outside the table: {extra:?}")));
    }
    Ok(shards)
}

/// Validate all 117 DFly2 tensors and config keys in `checkpoint` (host-only metadata check).
pub fn check_dfly_checkpoint(checkpoint: &Path) -> Result<usize> {
    let ckpt = DflyCheckpoint::open(checkpoint)?;
    Ok(ckpt.table().len())
}

/// The checkpoint's DFly2 family, checked ([`DflyCheckpoint::open`]); host side only.
pub(crate) struct DflyCheckpoint {
    root: PathBuf,
    table: Vec<Entry>,
    /// Tensor name -> shard file name.
    shards: BTreeMap<String, String>,
}

impl DflyCheckpoint {
    /// Read the checkpoint directory's index, its DFly2 shard headers and `config.json`, and check
    /// them against the table and the configuration DFly2 is built for. Reads no tensor data.
    pub(crate) fn open(checkpoint: &Path) -> Result<Self> {
        let raw = std::fs::read(checkpoint.join("config.json")).map_err(|e| error(format!("config.json: {e}")))?;
        check_config(&serde_json::from_slice(&raw).map_err(|e| error(format!("config.json: {e}")))?)?;
        let index = load_index(&checkpoint.join("model.safetensors.index.json"))?;
        let table = tensor_table();
        let shards = check_family(&table, &index.weight_map, |shard| {
            read_shard_header(&checkpoint.join(shard)).map(std::sync::Arc::new)
        })?;
        Ok(Self { root: checkpoint.to_path_buf(), table, shards })
    }

    /// The checked table.
    pub(crate) fn table(&self) -> &[Entry] {
        &self.table
    }

    fn entry(&self, name: &str) -> Result<&Entry> {
        self.table.iter().find(|entry| entry.name == name).ok_or_else(|| error(format!("{name} is not a DFly2 tensor")))
    }

    /// The data of tensor `name`, exactly its table bytes.
    pub(crate) fn read(&self, name: &str) -> Result<Vec<u8>> {
        let entry = self.entry(name)?;
        let shard = self.shards.get(name).ok_or_else(|| error(format!("{name} has no shard")))?;
        let bytes = read_tensor_bytes(&self.root.join(shard), name)?;
        if bytes.len() as u64 != entry.bytes() {
            return Err(error(format!("{name}: {} B read, {} B expected", bytes.len(), entry.bytes())));
        }
        Ok(bytes)
    }

    /// An FP8 weight `name` and its F32 block scales (widening BF16 `_scale_inv` when stored as BF16).
    pub(crate) fn fp8(&self, name: &str) -> Result<(Vec<u8>, Vec<u8>, usize, usize)> {
        let entry = self.entry(name)?;
        if entry.dtype != Dtype::F8E4M3 || entry.shape.len() != 2 {
            return Err(error(format!("{name} is not an FP8 matrix")));
        }
        let (n, k) = (entry.shape[0] as usize, entry.shape[1] as usize);
        let scale_name = format!("{name}_scale_inv");
        let scale_entry = self.entry(&scale_name)?;
        let scale_bytes = match &scale_entry.dtype {
            Dtype::BF16 => {
                let raw = self.read(&scale_name)?;
                let bf16: Vec<u16> = raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
                let mut f32_out = vec![0.0f32; bf16.len()];
                hy4f_kernels::fp8::bf16_scale_inv_to_f32(&bf16, &mut f32_out)
                    .map_err(|e| error(format!("{scale_name}: {e}")))?;
                f32_out.iter().flat_map(|v| v.to_le_bytes()).collect()
            }
            Dtype::F32 => self.read(&scale_name)?,
            other => return Err(error(format!("{scale_name}: unsupported scale dtype {other:?}"))),
        };
        Ok((self.read(name)?, scale_bytes, n, k))
    }

    /// The BF16 vector `vector`'s bytes.
    pub(crate) fn vector(&self, vector: Vector) -> Result<Vec<u8>> {
        let entry = self
            .table
            .iter()
            .find(|entry| entry.kind == Kind::Vector(vector))
            .ok_or_else(|| error(format!("no {vector:?} in the table")))?;
        self.read(&entry.name)
    }

    /// Draft layer `layer`'s `kv_b_proj` dequantised to BF16 `[28672, 512]` (little-endian bytes):
    /// Draft layer `layer`'s `kv_b_proj` as BF16 `[14336, 512]` (read directly when stored BF16).
    pub(crate) fn kv_b_bf16(&self, layer: usize) -> Result<Vec<u8>> {
        if layer >= DFLY_LAYERS {
            return Err(error(format!("draft layer {layer} is out of range")));
        }
        let name = format!("{DFLY_PREFIX}{layer}.self_attn.kv_b_proj.weight");
        if self.entry(&name)?.dtype == Dtype::BF16 {
            return self.read(&name);
        }
        let (weight, scales, n, k) = self.fp8(&name)?;
        let scales = f32_values(&scales);
        let mut out = vec![0u16; n * k];
        hy4f_kernels::fp8::block_dequant_to_bf16_host(&weight, &scales, n, k, &mut out)
            .map_err(|e| error(format!("draft layer {layer} kv_b_proj: {e}")))?;
        Ok(out.iter().flat_map(|v| v.to_le_bytes()).collect())
    }

    /// [`Self::kv_b_bf16`] of the draft layer at projection-bank key `key` (42 to 46) on this rank's
    /// device: the `Bank::open_layers` callback's value for those keys.
    pub(crate) fn kv_b_device(&self, key: u16) -> Result<DeviceBuf> {
        let layer = usize::from(key.checked_sub(DFLY_FIRST_KEY).ok_or_else(|| error(format!("key {key} is a trunk layer")))?);
        upload(&self.kv_b_bf16(layer)?)
    }

    /// Cast any BF16 DFly2 weight `name` to FP8 E4M3 with F32 (UE8M0-valued) block scales.
    pub(crate) fn cast_bf16_to_fp8(&self, name: &str) -> Result<(Vec<u8>, Vec<u8>, usize, usize)> {
        let entry = self.entry(name)?;
        let (n, k) = (entry.shape[0] as usize, entry.shape[1] as usize);
        let raw = self.read(&entry.name)?;
        let x: Vec<u16> = raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        let mut weight = vec![0u8; n * k];
        let mut scale = vec![0f32; n.div_ceil(128) * k.div_ceil(128)];
        hy4f_kernels::fp8::per_block_cast_to_fp8_ue8m0_host(&x, n, k, &mut weight, &mut scale)
            .map_err(|e| error(format!("{}: {e}", entry.name)))?;
        Ok((weight, scale.iter().flat_map(|v| v.to_le_bytes()).collect(), n, k))
    }

    /// `mtp_fusion.eh_proj` cast from the checkpoint's BF16 to FP8 E4M3 with UE8M0 block scales.
    #[allow(dead_code)]
    pub(crate) fn fusion_fp8(&self) -> Result<(Vec<u8>, Vec<u8>, usize, usize)> {
        self.cast_bf16_to_fp8(&format!("{DFLY_PREFIX}mtp_fusion.eh_proj.weight"))
    }

    /// The packs in the order [`DflyWeights::open`] makes them: (key, role, its parts' tensor names
    /// in part order), the five draft layers' then the shared key's.
    pub(crate) fn packs(&self) -> Vec<(u16, Role, Vec<String>)> {
        pack_plan(&self.table)
    }
}

/// The table's packs grouped by (key, role), parts in order.
fn pack_plan(table: &[Entry]) -> Vec<(u16, Role, Vec<String>)> {
    let mut plan: BTreeMap<(u16, Role), Vec<(u8, String)>> = BTreeMap::new();
    for entry in table {
        match entry.kind {
            Kind::Fp8 { key, role, part } | Kind::Bf16Cast { key, role, part } => {
                plan.entry((key, role)).or_default().push((part, entry.name.clone()))
            }
            _ => {}
        }
    }
    plan.into_iter()
        .map(|((key, role), mut parts)| {
            parts.sort();
            (key, role, parts.into_iter().map(|(_, name)| name).collect())
        })
        .collect()
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// `bytes` in a new allocation on this rank's device (a synchronous copy).
fn upload(bytes: &[u8]) -> Result<DeviceBuf> {
    let mut buffer = DeviceBuf::alloc(bytes.len()).map_err(error)?;
    buffer.write(0, bytes).map_err(error)?;
    Ok(buffer)
}

/// A view of `bytes` bytes of `storage` at `offset`.
fn view(storage: &DeviceBuf, offset: usize, bytes: usize) -> DeviceBuf {
    assert!(offset + bytes <= storage.bytes());
    DeviceBuf::from_dev_ptr(storage.ptr_at(offset).cast_mut(), bytes)
}

/// DFly2's shared BF16 vectors [6144] on this rank's device, after [`DflyWeights::open`] packed the
/// dense banks and handed the draft layers' norms to the norm runtime. The owner that keeps it
/// keeps it as long as the dense and norm owners it filled; its drop drains the rank stream.
pub(crate) struct DflyWeights {
    vectors: BTreeMap<Vector, DeviceBuf>,
    _storage: DeviceBuf,
    dense_bytes: usize,
    owner: Arc<Mutex<Stream>>,
    pointer: usize,
    actor: ThreadId,
    rank: i32,
}

impl DflyWeights {
    /// Load DFly2's weights on this rank (the order of the module documentation, step 3): every
    /// dense pack of [`DflyCheckpoint::packs`] into `dense` (draft layer i at 78 + i, the shared
    /// key 83), the draft layers' q_a, kv_a, input and post-attention norms into `norm` (weight
    /// sets 78 to 82, `attach_dfly_layers`; `norm` must be a trunk-only open with its residual
    /// bank), and the shared vectors here. `stream` is the rank stream `owner` holds (locked by the
    /// caller); every pack drains it. Refuses a dense owner with DFly2 banks already.
    pub(super) fn open(
        owner: Arc<Mutex<Stream>>,
        stream: &Stream,
        source: &DflyCheckpoint,
        dense: &mut Dense,
        norm: &mut NormRuntime,
    ) -> Result<Self> {
        // The dense owner checks the stream against its own (the rank stream) at every pack.
        if dense.dfly_bytes() != 0 || stream.as_raw().is_null() {
            return Err(error("DFly2 weights load once, on the rank stream"));
        }
        super::capacity_worker::startup_mark("dfly_open");
        for (key, role, names) in source.packs() {
            let inputs = names
                .iter()
                .map(|name| {
                    let (weight, scales, n, k) = match source.entry(name)?.kind {
                        Kind::Bf16Cast { .. } => source.cast_bf16_to_fp8(name)?,
                        _ => source.fp8(name)?,
                    };
                    Ok(Input { weight: upload(&weight)?, scales: upload(&scales)?, n, k })
                })
                .collect::<Result<Vec<_>>>()?;
            dense.pack(stream, key, role, &inputs)?;
        }
        if dense.dfly_bytes() as u64 != DFLY_DENSE_BYTES {
            return Err(error(format!("the DFly2 banks hold {} B, {DFLY_DENSE_BYTES} B expected", dense.dfly_bytes())));
        }
        super::capacity_worker::startup_mark("dfly_dense_packed");
        // The draft layers' norms: one allocation, handed to the norm runtime.
        let layer_vectors = |layer: u8| [Vector::QaNorm(layer), Vector::KvaNorm(layer), Vector::InputNorm(layer), Vector::PostNorm(layer)];
        let mut host = Vec::with_capacity(DFLY_NORM_BYTES as usize);
        let mut spans = Vec::new();
        for layer in 0..DFLY_LAYERS as u8 {
            for vector in layer_vectors(layer) {
                let bytes = source.vector(vector)?;
                spans.push((host.len(), bytes.len()));
                host.extend_from_slice(&bytes);
            }
        }
        if host.len() as u64 != DFLY_NORM_BYTES {
            return Err(error("draft layer norm bytes differ from their count"));
        }
        let norms = upload(&host)?;
        let (qkv, residual) = spans
            .chunks_exact(4)
            .map(|s| {
                let v = |i: usize| view(&norms, s[i].0, s[i].1);
                ([v(0), v(1)], [v(2), v(3)])
            })
            .unzip();
        norm.attach_dfly_layers(norms, qkv, residual)?;
        // The shared vectors: one allocation, kept here.
        let shared = [Vector::Enorm, Vector::Hnorm, Vector::FusionGate, Vector::HiddenNorm, Vector::EmbedNorm, Vector::FinalNorm];
        let mut host = Vec::with_capacity(DFLY_SHARED_VECTOR_BYTES as usize);
        for vector in shared {
            host.extend_from_slice(&source.vector(vector)?);
        }
        for layer in 0..DFLY_LAYERS as u8 {
            host.extend_from_slice(&source.vector(Vector::PostProjNorm(layer))?);
        }
        if host.len() as u64 != DFLY_SHARED_VECTOR_BYTES {
            return Err(error("shared vector bytes differ from their count"));
        }
        let storage = upload(&host)?;
        let width = HIDDEN as usize * 2;
        let mut vectors: BTreeMap<Vector, DeviceBuf> = shared
            .iter()
            .enumerate()
            .map(|(i, &vector)| (vector, view(&storage, i * width, width)))
            .collect();
        for layer in 0..DFLY_LAYERS as u8 {
            let off = (shared.len() + usize::from(layer)) * width;
            vectors.insert(Vector::PostProjNorm(layer), view(&storage, off, width));
        }
        super::capacity_worker::startup_mark("dfly_weights_open");
        Ok(Self {
            vectors,
            _storage: storage,
            dense_bytes: dense.dfly_bytes(),
            pointer: stream.as_raw() as usize,
            owner,
            actor: thread::current().id(),
            rank: current_device_index(),
        })
    }

    fn vector(&self, vector: Vector) -> &DeviceBuf {
        &self.vectors[&vector]
    }
    /// `mtp_fusion.enorm` [6144] BF16.
    pub(crate) fn enorm(&self) -> &DeviceBuf {
        self.vector(Vector::Enorm)
    }
    /// `mtp_fusion.hnorm` [6144] BF16.
    pub(crate) fn hnorm(&self) -> &DeviceBuf {
        self.vector(Vector::Hnorm)
    }
    /// `mtp_fusion.gate` [6144] BF16: slot 0's `e + gate * eh_proj(..)`.
    pub(crate) fn fusion_gate(&self) -> &DeviceBuf {
        self.vector(Vector::FusionGate)
    }
    /// `hidden_correction.hidden_norm` [6144] BF16.
    pub(crate) fn hidden_norm(&self) -> &DeviceBuf {
        self.vector(Vector::HiddenNorm)
    }
    /// `hidden_correction.embed_norm` [6144] BF16.
    pub(crate) fn embed_norm(&self) -> &DeviceBuf {
        self.vector(Vector::EmbedNorm)
    }
    /// `final_norm` [3072] BF16.
    pub(crate) fn final_norm(&self) -> &DeviceBuf {
        self.vector(Vector::FinalNorm)
    }
    /// Draft layer `index`'s sandwich norm `self_attn.post_proj_norm.weight` (`[3072]` BF16).
    pub(crate) fn post_proj_norm(&self, index: usize) -> Option<&DeviceBuf> {
        u8::try_from(index).ok().and_then(|i| self.vectors.get(&Vector::PostProjNorm(i)))
    }
    /// The dense banks' bytes this load added.
    pub(crate) fn dense_bytes(&self) -> usize {
        self.dense_bytes
    }
}

impl Drop for DflyWeights {
    fn drop(&mut self) {
        let _keep_owner = &self.owner;
        let stream = Stream::from_raw(self.pointer as *mut std::ffi::c_void);
        if self.actor != thread::current().id()
            || self.rank != current_device_index()
            || sync_kernel_writes(&stream, "DFly2 shared vector readers").is_err()
        {
            eprintln!("capacity-dfly-weights: unknown completion; abort with owners live");
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc as StdArc;

    fn shard_of(table: &[Entry], skip: Option<&str>, change: Option<(&str, Dtype, Vec<u64>)>) -> Shard {
        let mut tensors = BTreeMap::new();
        let mut offset = 0u64;
        for entry in table {
            if Some(entry.name.as_str()) == skip {
                continue;
            }
            let (dtype, shape) = match &change {
                Some((name, dtype, shape)) if *name == entry.name => (dtype.clone(), shape.clone()),
                _ => (entry.dtype.clone(), entry.shape.clone()),
            };
            let bytes = shape.iter().product::<u64>() * dtype.element_size().unwrap_or(1);
            tensors.insert(
                entry.name.clone(),
                crate::weights::safetensors::TensorInfo { dtype, shape, data_offsets: (offset, offset + bytes) },
            );
            offset += bytes;
        }
        Shard { tensors, data_start: 8 }
    }

    fn index_of(table: &[Entry]) -> BTreeMap<String, String> {
        table.iter().map(|entry| (entry.name.clone(), "model-00245-of-00245.safetensors".to_owned())).collect()
    }

    #[test]
    fn the_table_holds_the_130_entries_and_their_bytes() {
        let table = tensor_table();
        assert_eq!(table.len(), DFLY_ENTRIES);
        let names: std::collections::BTreeSet<_> = table.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names.len(), DFLY_ENTRIES, "no duplicate names");
        assert!(table.iter().all(|e| e.name.starts_with(DFLY_PREFIX)));
        // Every FP8 weight has its `_scale_inv` right after it, and nothing else is a scale.
        for (i, entry) in table.iter().enumerate() {
            let fp8 = matches!(entry.kind, Kind::Fp8 { .. });
            assert_eq!(fp8, entry.dtype == Dtype::F8E4M3, "{}", entry.name);
            if fp8 {
                assert_eq!(table[i + 1].name, format!("{}_scale_inv", entry.name));
                assert_eq!(table[i + 1].kind, Kind::Scale);
            }
        }
        assert_eq!(table.iter().filter(|e| e.kind == Kind::Scale).count(), DFLY_LAYERS * 6);
        let kinds = |f: fn(&Kind) -> bool| table.iter().filter(|e| f(&e.kind)).count();
        assert_eq!(kinds(|k| matches!(k, Kind::Fp8 { .. })), DFLY_LAYERS * 6);
        assert_eq!(kinds(|k| matches!(k, Kind::Bf16Cast { .. })), DFLY_LAYERS * 2 + 4);
        assert_eq!(kinds(|k| matches!(k, Kind::KvB { .. })), DFLY_LAYERS);
        assert_eq!(kinds(|k| matches!(k, Kind::Vector(_))), DFLY_LAYERS * 5 + 6);
        assert_eq!(kinds(|k| matches!(k, Kind::Sink)), DFLY_LAYERS);
        assert_eq!(kinds(|k| matches!(k, Kind::Unused)), 2);
    }

    #[test]
    fn the_pack_plan_covers_every_dfly_bank_once() {
        let plan = pack_plan(&tensor_table());
        assert_eq!(plan.len(), DFLY_LAYERS * 7 + 4);
        let mut bytes = 0usize;
        for (key, role, names) in &plan {
            let (n, k) = crate::r5_native_dense::dfly_bank_shape(*key, *role).unwrap_or_else(|| panic!("{key} {role:?}"));
            bytes += crate::r5_native_dense::packed_bytes(n, k);
            if *role == Role::QkvA {
                assert!(names[0].ends_with("q_a_proj.weight") && names[1].ends_with("kv_a_proj_with_mqa.weight"));
            } else {
                assert_eq!(names.len(), 1, "{key} {role:?}");
            }
        }
        for key in DFLY_FIRST_KEY..DFLY_SHARED_KEY {
            let roles: Vec<Role> = plan.iter().filter(|p| p.0 == key).map(|p| p.1).collect();
            let mut want = crate::r5_native_dense::DFLY_LAYER_ROLES.to_vec();
            want.sort();
            assert_eq!(roles, want, "key {key}");
        }
        assert_eq!(bytes as u64, DFLY_DENSE_BYTES);
    }

    #[test]
    fn the_family_check_takes_the_table_and_refuses_any_difference() {
        let table = tensor_table();
        let shard = StdArc::new(shard_of(&table, None, None));
        let map = index_of(&table);
        let shards = check_family(&table, &map, |_| Ok(shard.clone())).unwrap();
        assert_eq!(shards.len(), DFLY_ENTRIES);
        // A missing index entry, a missing header entry, a dtype or shape change, an extra tensor.
        let mut short = map.clone();
        short.remove(&format!("{DFLY_PREFIX}final_norm.weight"));
        assert!(check_family(&table, &short, |_| Ok(shard.clone())).unwrap_err().to_string().contains("index has no"));
        let name = format!("{DFLY_PREFIX}2.mlp.down_proj.weight");
        let missing = StdArc::new(shard_of(&table, Some(&name), None));
        assert!(check_family(&table, &map, |_| Ok(missing.clone())).unwrap_err().to_string().contains("does not declare"));
        let bf16 = StdArc::new(shard_of(&table, None, Some((&name, Dtype::BF16, vec![6144, 18432]))));
        assert!(check_family(&table, &map, |_| Ok(bf16.clone())).unwrap_err().to_string().contains("the table has F8_E4M3"));
        let wide = StdArc::new(shard_of(&table, None, Some((&name, Dtype::F8E4M3, vec![6144, 16384]))));
        assert!(check_family(&table, &map, |_| Ok(wide.clone())).is_err());
        let mut extra = map.clone();
        extra.insert(format!("{DFLY_PREFIX}5.input_layernorm.weight"), "model-00245-of-00245.safetensors".into());
        assert!(check_family(&table, &extra, |_| Ok(shard.clone())).unwrap_err().to_string().contains("outside the table"));
        // The trunk's tensors are not the family's.
        let mut trunk = map.clone();
        trunk.insert("model.layers.0.input_layernorm.weight".into(), "model-00001-of-00245.safetensors".into());
        assert!(check_family(&table, &trunk, |_| Ok(shard.clone())).is_ok());
    }

    /// The real checkpoint's shard header and configuration (header and config only, no tensor data
    /// beyond two small vectors and the sinks). Runs when HY4F_WEIGHTS names the Hy4f FP8 checkpoint.
    #[test]
    fn the_table_equals_the_real_checkpoint_header() {
        let Some(dir) = std::env::var_os("HY4F_WEIGHTS") else {
            eprintln!("HY4F_WEIGHTS unset: the real-checkpoint check is skipped");
            return;
        };
        let dir = Path::new(&dir);
        let source = DflyCheckpoint::open(dir).unwrap();
        let shards: std::collections::BTreeSet<&String> = source.shards.values().collect();
        assert_eq!(shards.into_iter().collect::<Vec<_>>(), vec!["model-00245-of-00245.safetensors"]);
        // The header, parsed apart from the loader: every name, dtype and shape of the family.
        use std::io::Read;
        let mut file = std::fs::File::open(dir.join("model-00245-of-00245.safetensors")).unwrap();
        let mut word = [0u8; 8];
        file.read_exact(&mut word).unwrap();
        let mut text = vec![0u8; u64::from_le_bytes(word) as usize];
        file.read_exact(&mut text).unwrap();
        let header: serde_json::Value = serde_json::from_slice(&text).unwrap();
        let family: Vec<&String> =
            header.as_object().unwrap().keys().filter(|name| name.starts_with(DFLY_PREFIX)).collect();
        assert_eq!(family.len(), DFLY_ENTRIES);
        for entry in source.table() {
            let got = &header[&entry.name];
            assert_eq!(got["dtype"], entry.dtype.name(), "{}", entry.name);
            assert_eq!(got["shape"], serde_json::json!(entry.shape), "{}", entry.name);
        }
        let vector = source.vector(Vector::FinalNorm).unwrap();
        assert_eq!(vector.len(), 6144 * 2);
        let sinks = crate::attention_sinks::load_dfly(dir).unwrap();
        assert_eq!(sinks.len(), DFLY_LAYERS * 64);
        assert!(sinks.iter().all(|v| v.is_finite()));
        eprintln!(
            "DFLY_CHECKPOINT entries={} bytes={} sinks[0]={} sinks[319]={}",
            source.table().len(),
            source.table().iter().map(Entry::bytes).sum::<u64>(),
            sinks[0],
            sinks[319]
        );
    }

    #[test]
    fn the_configuration_check_names_the_key_that_differs() {
        let fixture = serde_json::json!({
            "dfly_num_hidden_layers": 5, "dfly_block_size": 6, "dfly_mask_token_id": 120009,
            "dfly_target_kv_layers": [25, 29, 33, 37, 41], "dfly_target_index_layer": [25, 29, 33, 37, 41],
            "dfly_target_index_topk": 2048, "dfly_mlp_type": "dense", "dfly_enable_ihc": false,
            "dfly_mtp_fusion": "slot0", "dfly_enable_hidden_correction": true, "dfly_attn_causal": true,
        });
        check_config(&fixture).unwrap();
        for (key, value) in [
            ("dfly_num_hidden_layers", serde_json::json!(4)),
            ("dfly_mask_token_id", serde_json::json!(120008)),
            ("dfly_target_kv_layers", serde_json::json!([25, 29, 33, 37, 40])),
            ("dfly_enable_ihc", serde_json::json!(true)),
            ("dfly_mlp_type", serde_json::json!("moe")),
        ] {
            let mut changed = fixture.clone();
            changed[key] = value;
            assert!(check_config(&changed).unwrap_err().to_string().contains(key), "{key}");
        }
        let mut missing = fixture.clone();
        missing.as_object_mut().unwrap().remove("dfly_block_size");
        assert!(check_config(&missing).unwrap_err().to_string().contains("has no dfly_block_size"));
        if let Some(dir) = std::env::var_os("HY4F_WEIGHTS") {
            let raw = std::fs::read(Path::new(&dir).join("config.json")).unwrap();
            check_config(&serde_json::from_slice(&raw).unwrap()).unwrap();
        }
    }

    /// `capacity::Options` with DFly2: one to five drafts (K), more than 64 rows per step, no MTP and
    /// no verify graph; 1 + K greedy rows per request; the startup bound adds the workspace's reserve,
    /// the same for every K.
    #[test]
    fn dfly_options_take_one_to_five_drafts_wide_steps_and_no_mtp_or_verify_graph() {
        use crate::forward_device::capacity::{cache_upper_bound, Options};
        let served = Options {
            rank: 0,
            resident_tokens: 1_000_064,
            chunk_rows: 4096,
            score_bytes: 536_870_912,
            active_per_rank: 32,
            mtp: false,
            mtp_drafts: DFLY_DRAFTS as u8,
            verify_graph: false,
            verify_shared_overlap: false,
            dfly: true,
            batch_invariant: true,
            share_qkv_gate_quant: false,
            static_sparse_decode: false,
            vision_reserve_bytes: 0,
            step_rows: 8192,
            pooled_prefill: false,
        };
        served.validate().unwrap();
        assert_eq!(served.output_rows(), 32 * DFLY_BLOCK_ROWS);
        let off = Options { dfly: false, mtp_drafts: 1, ..served };
        off.validate().unwrap();
        assert_eq!(off.output_rows(), 32);
        let main = 1 << 30;
        for k in 1..=DFLY_DRAFTS as u8 {
            let options = Options { mtp_drafts: k, ..served };
            options.validate().unwrap();
            assert_eq!(options.output_rows(), 32 * (1 + usize::from(k)), "K = {k}");
            assert_eq!(cache_upper_bound(&options, main) - cache_upper_bound(&off, main), DFLY_WORKSPACE_RESERVE, "K = {k}");
        }
        for (what, invalid) in [
            ("no drafts", Options { mtp_drafts: 0, ..served }),
            ("six drafts", Options { mtp_drafts: 6, ..served }),
            ("seven drafts", Options { mtp_drafts: 7, ..served }),
            ("64 rows", Options { chunk_rows: 64, ..served }),
            ("verify graph", Options { verify_graph: true, ..served }),
            ("MTP", Options { mtp: true, ..served }),
        ] {
            assert!(invalid.validate().is_err(), "{what}");
        }
        // Off: drafts mean nothing without DFly2 (refused); one is the plain configuration.
        for k in 2..=DFLY_DRAFTS as u8 {
            assert!(Options { dfly: false, mtp_drafts: k, ..served }.validate().is_err(), "off with K = {k}");
        }
    }

    #[test]
    fn the_byte_totals_add_up() {
        assert_eq!(DFLY_NORM_BYTES, 5 * (1024 + 512 + 2 * 3072) * 2);
        assert_eq!(DFLY_SHARED_VECTOR_BYTES, (6 + 5) * 3072 * 2);
        assert_eq!(DFLY_KV_B_BYTES, 2 * 5 * 14_336 * 512);
        assert_eq!(DFLY_SINK_BYTES, 5 * 64 * 4);
        assert_eq!(
            DFLY_WEIGHT_BYTES,
            DFLY_DENSE_BYTES + DFLY_KV_B_BYTES + DFLY_NORM_BYTES + DFLY_SHARED_VECTOR_BYTES + DFLY_SINK_BYTES
        );
    }
}
