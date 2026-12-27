//! Weight loading for the GLM-5.3 FP8 checkpoint.
//!
//! Three layers, in the order the loader needs them:
//!
//! 1. [`safetensors`] -- header and `index.json` parsing (ported from the in-repo
//!    V4-Flash-line baseline, read-only);
//! 2. [`registry`] -- what a tensor name *is* (`TensorRole`), driven by the name
//!    plus the presence of a `weight_scale` sibling;
//! 3. [`plan`] -- the load plan and its contract checks.
//!
//! Two transforms of tensor bytes sit beside them: [`cast`] (the BF16 -> FP8 cast at load) and
//! [`indexer_layout`] (each DSA indexer head's RoPE half moved to the front, as SGLang's loader does).
//!
//! Deliberately absent: any device upload (that is the loader step with the
//! kernels) and any re-quantization. Reading a plan never touches tensor bytes.

pub mod cast;
pub mod indexer_layout;
pub mod plan;
pub mod registry;
pub mod safetensors;

pub use plan::{
    build_plan, index_path, load_sha_manifest, parse_sha_manifest, CastSource, LoadPlan,
    ManifestEntry, PlanCounters, PlanEntry, PlanFilter, PlanOptions, ScaleInfo,
};
pub use registry::{
    active_revert_set, classify, classify_in, is_scale_name, scale_base_name, select_revert_set, skipped_family,
    ExpertProj, IhcField, IhcPart,
    full_indexer_layer, linear_family, reverted, reverted_extra_bytes, reverted_extra_bytes_in, reverted_in,
    reverted_weights, reverted_weights_in, served_bf16, served_bf16_in, Bf16Family, Bf16Revert, BF16_REVERT,
    BF16_REVERT_ATTENTION_INPUTS, RevertCounts, RevertSet,
    CHECKPOINT_BF16_LINEARS, EXPECTED_BF16_INDEXER_WEIGHTS, EXPECTED_BF16_LINEAR_WEIGHTS, EXPECTED_BF16_REVERT_WEIGHTS,
    EXPECTED_BF16_SHARED_WEIGHTS,
    IndexerProj, LinearProj, MtpKind, NormKind, TensorRole, EXPECTED_CAST_WEIGHTS,
    EXPECTED_CHECKPOINT_SCALES, EXPECTED_INDEX_ENTRIES, EXPECTED_QUANTIZED_WEIGHTS,
    EXPECTED_SKIPPED_ENTRIES, EXPECTED_TOTAL_TENSORS, EXPECTED_UNQUANTIZED_WEIGHTS,
    EXPECTED_WEIGHTS, SCALE_SUFFIX,
};
pub use safetensors::{
    header_cache_clear, header_cache_stats, header_cache_stats_of, load_index, merge_shards,
    parse_index, parse_shard_header, read_shard_header, read_shard_header_uncached,
    read_tensor_bytes, read_tensor_range, verify_index_count, Dtype, MergedStore,
    SafetensorsIndex, Shard, TensorInfo,
};

use crate::{Error, Result};

/// What a full-precision row's finite-value scan found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NonFiniteScan {
    /// Number of non-finite values (`inf` or `NaN`).
    pub count: u64,
    /// Element index of the first non-finite value, when there is one.
    pub first: Option<u64>,
}

impl NonFiniteScan {
    /// True when every value of the row is finite.
    pub fn is_finite(&self) -> bool {
        self.count == 0
    }
}

/// Scan one full-precision tensor's bytes for non-finite values, element by element.
///
/// This is the **load-time** half of the diagnosis: a router gate row that is
/// already non-finite in the checkpoint is a checkpoint finding, and it must be
/// named here (tensor + element index) instead of surfacing much later as the
/// router's "gate weight is NaN" refusal on the device. The scan is deliberately
/// dtype-explicit and refuses a dtype it cannot read (`F8_*`, integer, unknown)
/// rather than guessing, and it refuses a byte length that is not a whole number
/// of elements, so a short read can never be scanned as if it were complete.
pub fn scan_non_finite(dtype: &Dtype, bytes: &[u8]) -> Result<NonFiniteScan> {
    let elem = match dtype {
        Dtype::BF16 | Dtype::F16 => 2usize,
        Dtype::F32 => 4usize,
        other => {
            return Err(Error::new(format!(
                "weights: a finite-value scan of dtype {other} is not defined (only the \
                 full-precision BF16/F16/F32 roles are scanned); refusing to guess"
            )))
        }
    };
    if !bytes.len().is_multiple_of(elem) {
        return Err(Error::new(format!(
            "weights: a {} B buffer of dtype {dtype} is not a whole number of {elem}-byte \
             elements; refusing to scan a truncated row",
            bytes.len()
        )));
    }
    let mut scan = NonFiniteScan::default();
    for (index, chunk) in bytes.chunks_exact(elem).enumerate() {
        let finite = match (dtype, elem) {
            // bf16: an all-ones exponent is inf (zero mantissa) or NaN (non-zero).
            (Dtype::BF16, _) => {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                bits & 0x7F80 != 0x7F80
            }
            // f16: the same test on the 5-bit exponent.
            (Dtype::F16, _) => {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                bits & 0x7C00 != 0x7C00
            }
            // f32: the same test on the 8-bit exponent.
            _ => {
                let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                bits & 0x7F80_0000 != 0x7F80_0000
            }
        };
        if !finite {
            scan.count += 1;
            if scan.first.is_none() {
                scan.first = Some(index as u64);
            }
        }
    }
    Ok(scan)
}

/// The load-time refusal text for a non-finite full-precision checkpoint row.
pub fn non_finite_row_refusal(name: &str, dtype: &Dtype, scan: &NonFiniteScan) -> Error {
    Error::new(format!(
        "weights: checkpoint tensor {name} ({dtype}) has {} non-finite value(s) (first at \
         element {}); a full-precision row is loaded as declared, so this is a checkpoint \
         finding -- refusing at load time rather than letting a NaN reach the device",
        scan.count,
        scan.first.unwrap_or(0)
    ))
}
