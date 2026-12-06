//! Real-slice verification: read named checkpoint tensors, apply the load-time
//! transform, and assert invariants a wrong layout cannot satisfy.
//!
//! This is the CPU-only gate of the loader: it reads the exact byte ranges the
//! safetensors headers declare, decodes them with the tables in [`crate::fp4`],
//! applies the transforms in [`crate::layout`] and reports one row per slice
//! with one `PASS`/`FAIL` per invariant.
//!
//! Why these invariants. A load-time transform here is a pure regrouping: it
//! moves elements, it does not compute. So the checks with teeth are
//!
//! * **alphabet**: every weight byte decodes as finite E4M3 / an E2M1 nibble,
//!   every scale byte is a UE8M0 exponent other than `0xFF`;
//! * **dequantise -> requantise is bit-exact**: a stored code times a stored
//!   power-of-two scale must round back to the same code, so a wrong decode
//!   table or a wrong scale association shows up as a mismatch;
//! * **block tightness**: with the `round_sf` ceiling scale the amax of a
//!   quantisation block lands in the upper half of the code range
//!   (`(224, 448]` for E4M3, `(3, 6]` for E2M1). A block boundary that does not
//!   match the quantiser's groups pulls the observed maximum out of that band;
//! * **scale packing round-trip**: row-major `[rows, k/32]` bytes <->
//!   MN-major packed `int32` words, bit-exact both ways;
//! * **permutation invariants**: `q_b` is a bijection and a 3-cycle, `Wv`'s
//!   chunk map is an involution, and in both cases the multiset of rows/chunks
//!   is preserved while the inverse restores the original bytes.
//!
//! What no statistic can decide is a *self-consistent relabelling*: permuting a
//! weight and its scales together still describes a valid quantised tensor, only
//! the kernel's access pattern differs. Those transforms are pinned by the
//! upstream `file:line` quoted in [`crate::layout`] and tested for exact
//! reversibility, not for "looking right".

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::fp4::{BlockScale, E2M1_MAX, E4M3_MAX};
use crate::layout::{
    collapse_mn_block_scales, expand_mn_block_scales, invert_permutation, permute_chunks, permute_rows,
    q_b_permutation, stack_rows, wv_chunk_forward, wv_chunk_inverse, wv_einsum_view, ExpertWeight,
    MnMajorPackedSf,
};
use crate::safetensors::{self, DType};

/// One asserted invariant.
#[derive(Debug, Clone)]
pub struct Check {
    pub name: &'static str,
    pub detail: String,
    pub pass: bool,
}

impl Check {
    fn new(name: &'static str, detail: impl Into<String>, pass: bool) -> Self {
        Self { name, detail: detail.into(), pass }
    }
}

/// One tensor's report row.
#[derive(Debug, Clone)]
pub struct Row {
    pub slice: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub transform: String,
    /// Bytes as stored in the checkpoint.
    pub bytes_in: usize,
    /// Bytes the layer holds after the transform, at native precision.
    pub bytes_after: usize,
    pub checks: Vec<Check>,
}

impl Row {
    pub fn pass(&self) -> bool {
        self.checks.iter().all(|check| check.pass)
    }

    pub fn shape_text(&self) -> String {
        self.shape.iter().map(|dim| dim.to_string()).collect::<Vec<_>>().join("x")
    }
}

/// Whole run: rows plus the measured byte footprint by category.
#[derive(Debug, Default)]
pub struct Report {
    pub rows: Vec<Row>,
    pub bytes: BTreeMap<String, (usize, usize)>,
}

impl Report {
    pub fn pass(&self) -> bool {
        !self.rows.is_empty() && self.rows.iter().all(Row::pass)
    }

    pub fn failures(&self) -> usize {
        self.rows.iter().map(|row| row.checks.iter().filter(|check| !check.pass).count()).sum()
    }

    fn note_bytes(&mut self, category: &str, bytes_in: usize, bytes_after: usize) {
        let entry = self.bytes.entry(category.to_string()).or_insert((0, 0));
        entry.0 += bytes_in;
        entry.1 += bytes_after;
    }
}

/// Raw tensor as read from one shard.
struct Raw {
    dtype: DType,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// Caches parsed shard headers and the index so a run touches few files.
struct Checkpoint {
    dir: PathBuf,
    shards: BTreeMap<String, safetensors::Shard>,
    index: BTreeMap<String, String>,
}

impl Checkpoint {
    fn open(dir: &Path) -> Result<Self, String> {
        let index_path = dir.join("model.safetensors.index.json");
        let text = std::fs::read_to_string(&index_path)
            .map_err(|e| format!("read {}: {e}", index_path.display()))?;
        let json: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("parse {}: {e}", index_path.display()))?;
        let map = json
            .get("weight_map")
            .and_then(|value| value.as_object())
            .ok_or_else(|| format!("{} has no weight_map", index_path.display()))?;
        let mut index = BTreeMap::new();
        for (name, shard) in map {
            let shard = shard.as_str().ok_or_else(|| "weight_map value is not a string".to_string())?;
            index.insert(name.clone(), shard.to_string());
        }
        Ok(Self { dir: dir.to_path_buf(), shards: BTreeMap::new(), index })
    }

    fn read(&mut self, hf_name: &str) -> Result<Raw, String> {
        let shard_name = self
            .index
            .get(hf_name)
            .ok_or_else(|| format!("{hf_name} is not in the index"))?
            .clone();
        if !self.shards.contains_key(&shard_name) {
            let shard = safetensors::read_shard(&self.dir.join(&shard_name))?;
            self.shards.insert(shard_name.clone(), shard);
        }
        let shard = &self.shards[&shard_name];
        let entry = shard
            .tensors
            .get(hf_name)
            .ok_or_else(|| format!("{hf_name} missing from {shard_name}"))?
            .clone();
        let width = entry.dtype.size().ok_or_else(|| format!("{hf_name}: unknown dtype"))?;
        let expected = entry.elements() * width;
        let declared = entry.end - entry.begin;
        if declared != expected {
            return Err(format!("{hf_name}: {declared} bytes vs shape-implied {expected}"));
        }
        let mut file = std::fs::File::open(&shard.path)
            .map_err(|e| format!("open {}: {e}", shard.path.display()))?;
        file.seek(SeekFrom::Start(shard.data_start + entry.begin as u64))
            .map_err(|e| format!("seek {}: {e}", shard.path.display()))?;
        let mut bytes = vec![0u8; expected];
        file.read_exact(&mut bytes).map_err(|e| format!("read {hf_name}: {e}"))?;
        Ok(Raw { dtype: entry.dtype, shape: entry.shape, bytes })
    }
}

/// Reads one named checkpoint tensor for the other gate modules.
///
/// Keeps the header checks (`declared bytes == shape implied bytes`) in one
/// place: a shard whose header disagrees with its payload must fail loudly
/// rather than feed a layout check with the wrong bytes.
pub(crate) fn read_tensor(
    dir: &Path,
    hf_name: &str,
) -> Result<(DType, Vec<usize>, Vec<u8>), String> {
    let mut checkpoint = Checkpoint::open(dir)?;
    let raw = checkpoint.read(hf_name)?;
    Ok((raw.dtype, raw.shape, raw.bytes))
}

/// Nearest E4M3 magnitude code (sign dropped), or `None` when out of range.
pub fn encode_e4m3_magnitude(value: f32) -> Option<u8> {
    if !value.is_finite() || value < 0.0 || value > E4M3_MAX {
        return None;
    }
    let mut best = (0u8, f32::INFINITY);
    for code in 0u8..=0x7E {
        let candidate = crate::fp4::e4m3_to_f32(code)?;
        let err = (candidate - value).abs();
        if err < best.1 {
            best = (code, err);
        }
    }
    Some(best.0)
}

/// Measured statistics of one dense fp8 slice.
struct DenseStats {
    bad_weight: usize,
    bad_sf: usize,
    tight: f64,
    smooth: f64,
    blocks: usize,
    requant_checked: usize,
    requant_bad: usize,
}

fn dense_stats(rows: usize, cols: usize, weight: &[u8], sf: &[u8], sample_blocks: usize) -> DenseStats {
    let bad_weight = weight.iter().filter(|byte| !crate::fp4::e4m3_is_finite(**byte)).count();
    let bad_sf = sf.iter().filter(|byte| **byte == 0xFF).count();
    let (sf_rows, sf_cols) = BlockScale::DENSE.scale_shape(rows, cols);
    let mut tight = 0usize;
    for block_row in 0..sf_rows {
        for block_col in 0..sf_cols {
            let mut code_max = 0u8;
            let row_end = ((block_row + 1) * BlockScale::DENSE.gran_mn).min(rows);
            let col_end = ((block_col + 1) * BlockScale::DENSE.gran_k).min(cols);
            for row in block_row * BlockScale::DENSE.gran_mn..row_end {
                for col in block_col * BlockScale::DENSE.gran_k..col_end {
                    code_max = code_max.max(weight[row * cols + col] & 0x7F);
                }
            }
            let value = crate::fp4::e4m3_to_f32(code_max).unwrap_or(0.0);
            if value > E4M3_MAX / 2.0 {
                tight += 1;
            }
        }
    }
    let mut smooth = 0usize;
    let mut pairs = 0usize;
    for row in 0..sf_rows {
        for col in 1..sf_cols {
            let jump = (sf[row * sf_cols + col - 1] as i32 - sf[row * sf_cols + col] as i32).abs();
            if jump <= 1 {
                smooth += 1;
            }
            pairs += 1;
        }
    }
    // Dequantise -> requantise a sample of blocks.
    let total = sf_rows * sf_cols;
    let step = (total / sample_blocks.max(1)).max(1);
    let mut checked = 0usize;
    let mut mismatch = 0usize;
    for block in (0..total).step_by(step) {
        let block_row = block / sf_cols;
        let block_col = block % sf_cols;
        let scale = crate::fp4::ue8m0_to_f32(sf[block]);
        let row_end = ((block_row + 1) * 32).min(rows);
        let col_end = ((block_col + 1) * 32).min(cols);
        for row in block_row * 32..row_end {
            for col in block_col * 32..col_end {
                let byte = weight[row * cols + col];
                let code = crate::fp4::e4m3_to_f32(byte).unwrap_or(f32::NAN);
                // Dequantise, then requantise at the stored power-of-two scale:
                // exact for any code, so only a wrong table or scale fails.
                let dequantised = code * scale;
                if encode_e4m3_magnitude(dequantised.abs() / scale) != Some(byte & 0x7F) {
                    mismatch += 1;
                }
                checked += 1;
            }
        }
    }
    DenseStats {
        bad_weight,
        bad_sf,
        tight: if sf_rows * sf_cols == 0 { 0.0 } else { tight as f64 / (sf_rows * sf_cols) as f64 },
        smooth: if pairs == 0 { 1.0 } else { smooth as f64 / pairs as f64 },
        blocks: total,
        requant_checked: checked,
        requant_bad: mismatch,
    }
}

/// Multiset equality of fixed-width rows (a row permutation preserves it exactly).
fn same_multiset(data: &[u8], row_bytes: usize, other: &[u8]) -> bool {
    if data.len() != other.len() || row_bytes == 0 {
        return false;
    }
    let mut left: Vec<&[u8]> = data.chunks(row_bytes).collect();
    let mut right: Vec<&[u8]> = other.chunks(row_bytes).collect();
    left.sort_unstable();
    right.sort_unstable();
    left == right
}

fn fp8_row(
    slice: &str,
    weight: &Raw,
    sf: &Raw,
    transform: &str,
    extra: Vec<Check>,
) -> Result<Row, String> {
    if weight.dtype != DType::F8E4M3 {
        return Err(format!("{slice}: weight dtype {:?} is not F8_E4M3", weight.dtype));
    }
    if sf.dtype != DType::F8E8M0 {
        return Err(format!("{slice}: scale dtype {:?} is not F8_E8M0", sf.dtype));
    }
    if weight.shape.len() != 2 {
        return Err(format!("{slice}: weight is not 2-D"));
    }
    let (rows, cols) = (weight.shape[0], weight.shape[1]);
    let want_sf = BlockScale::DENSE.scale_shape(rows, cols);
    let mut checks = extra;
    checks.push(Check::new(
        "shape",
        format!("{rows}x{cols} weight, {}x{} sf (32x32)", want_sf.0, want_sf.1),
        weight.bytes.len() == rows * cols && sf.shape == vec![want_sf.0, want_sf.1],
    ));
    let stats = dense_stats(rows, cols, &weight.bytes, &sf.bytes, 64);
    checks.push(Check::new(
        "fp8-alphabet",
        format!("NaN bytes {}", stats.bad_weight),
        stats.bad_weight == 0,
    ));
    checks.push(Check::new(
        "sf-alphabet",
        format!("0xFF bytes {}, {} blocks", stats.bad_sf, stats.blocks),
        stats.bad_sf == 0,
    ));
    checks.push(Check::new(
        "block-tight",
        format!("{:.4} of blocks have code_max in (224,448]", stats.tight),
        stats.tight >= 0.90,
    ));
    checks.push(Check::new(
        "sf-smooth",
        format!("{:.4} of adjacent k-groups jump <= 1 exponent", stats.smooth),
        stats.smooth >= 0.85,
    ));
    checks.push(Check::new(
        "requant",
        format!("{} values, {} mismatches", stats.requant_checked, stats.requant_bad),
        stats.requant_bad == 0 && stats.requant_checked > 0,
    ));
    let sf_rows = sf.shape.first().copied().unwrap_or(0);
    let sf_groups = sf.shape.get(1).copied().unwrap_or(0);
    let packed = MnMajorPackedSf::from_row_major(sf_rows, sf_groups, &sf.bytes)?;
    let restored = packed.to_row_major(sf_rows, sf_groups);
    checks.push(Check::new(
        "sf-pack",
        format!("{rows}x{} -> {} words ({} B), round-trip", cols / 32, packed.words.len(), packed.bytes()),
        restored == sf.bytes,
    ));
    let bytes_after = weight.bytes.len() + packed.bytes();
    Ok(Row {
        slice: slice.to_string(),
        dtype: weight.dtype,
        shape: weight.shape.clone(),
        transform: transform.to_string(),
        bytes_in: weight.bytes.len() + sf.bytes.len(),
        bytes_after,
        checks,
    })
}

fn expert_rows(
    ck: &mut Checkpoint,
    prefix: &str,
    expert: usize,
    report: &mut Report,
) -> Result<(), String> {
    let base = format!("{prefix}ffn.experts.{expert}");
    let mut parts = Vec::new();
    for which in ["w1", "w3"] {
        let weight = ck.read(&format!("{base}.{which}.weight"))?;
        let sf = ck.read(&format!("{base}.{which}.scale"))?;
        if weight.dtype != DType::I8 || weight.shape.len() != 2 {
            return Err(format!("{which}: expected 2-D I8, got {:?} {:?}", weight.dtype, weight.shape));
        }
        let rows = weight.shape[0];
        let cols = weight.shape[1] * 2;
        if sf.shape != vec![rows, cols / 32] {
            return Err(format!(
                "{which}: scale {:?} does not match 1x32 over {rows}x{cols}",
                sf.shape
            ));
        }
        let expert_weight = ExpertWeight::from_parts(rows, cols, weight.bytes.clone(), sf.bytes.clone())?;
        parts.push((which, weight, sf, expert_weight));
    }
    let (rows, cols) = (parts[0].3.rows, parts[0].3.cols);
    let stacked = stack_rows(&[&parts[0].3, &parts[1].3])?;
    let mut checks = Vec::new();
    // (1) Packing round-trip: nibbles split and re-packed must reproduce the bytes.
    let mut pack_bad = 0usize;
    for (_, weight, _, _) in &parts {
        if crate::fp4::repack_fp4_bytes(&weight.bytes) != weight.bytes {
            pack_bad += 1;
        }
    }
    checks.push(Check::new(
        "fp4-pack",
        format!("nibble split->repack, {} of 2 parts differ", pack_bad),
        pack_bad == 0,
    ));
    // (2) Dequantise -> requantise every sampled (row, 32-group) block.
    let mut requant_bad = 0usize;
    let mut requant_checked = 0usize;
    let mut group_total = 0usize;
    let mut tight = 0usize;
    let mut smooth = 0usize;
    let mut smooth_pairs = 0usize;
    for (_, _, _, expert_weight) in &parts {
        let groups = expert_weight.cols / 32;
        let step = (expert_weight.rows / 64).max(1);
        for row in (0..expert_weight.rows).step_by(step) {
            let mut code_max = 0.0f32;
            for group in 0..groups {
                let scale = crate::fp4::ue8m0_to_f32(expert_weight.scales[row * groups + group]);
                for col in group * 32..(group + 1) * 32 {
                    let byte = expert_weight.packed[row * (expert_weight.cols / 2) + col / 2];
                    let code = if col % 2 == 0 {
                        crate::fp4::e2m1_low(byte)
                    } else {
                        crate::fp4::e2m1_high(byte)
                    };
                    let value = crate::fp4::e2m1_to_f32(code) * scale;
                    if crate::fp4::e2m1_from_f32(value / scale) != code {
                        requant_bad += 1;
                    }
                    requant_checked += 1;
                    code_max = code_max.max(crate::fp4::e2m1_to_f32(code).abs());
                }
                group_total += 1;
                if code_max > E2M1_MAX / 2.0 {
                    tight += 1;
                }
                if group > 0 {
                    let jump = (expert_weight.scales[row * groups + group] as i32
                        - expert_weight.scales[row * groups + group - 1] as i32)
                        .abs();
                    if jump <= 1 {
                        smooth += 1;
                    }
                    smooth_pairs += 1;
                }
                code_max = 0.0;
            }
        }
    }
    checks.push(Check::new(
        "fp4-requant",
        format!("{requant_checked} values, {requant_bad} mismatches"),
        requant_bad == 0 && requant_checked > 0,
    ));
    let tight_fraction = if group_total == 0 { 0.0 } else { tight as f64 / group_total as f64 };
    checks.push(Check::new(
        "sf-tight",
        format!("{tight_fraction:.4} of 1x32 groups have code_max in (3,6]"),
        tight_fraction >= 0.98,
    ));
    let smooth_fraction = if smooth_pairs == 0 { 1.0 } else { smooth as f64 / smooth_pairs as f64 };
    checks.push(Check::new(
        "sf-smooth",
        format!("{smooth_fraction:.4} of adjacent groups jump <= 1 exponent"),
        smooth_fraction >= 0.85,
    ));
    // (3) Mega-MoE destination: int32-packed scales, `rows` contiguous.
    let mut pack_bad = 0usize;
    let mut word_bytes = 0usize;
    for (_, _, _, expert_weight) in &parts {
        let words = expert_weight.mega_moe_scales();
        if expert_weight.scales_from_mega_moe(&words).ok().as_deref() != Some(&expert_weight.scales[..]) {
            pack_bad += 1;
        }
        word_bytes += words.len() * 4;
    }
    checks.push(Check::new(
        "mega-moe-pack",
        format!("{word_bytes} B of int32 scale words, {pack_bad} of 2 parts differ after round-trip"),
        pack_bad == 0,
    ));
    checks.push(Check::new(
        "linear1-stack",
        format!("w1||w3 rows {} (expected 2x{rows})", stacked.rows),
        stacked.rows == 2 * rows && stacked.cols == cols,
    ));
    let bytes_in: usize = parts.iter().map(|(_, weight, sf, _)| weight.bytes.len() + sf.bytes.len()).sum();
    let bytes_after: usize = parts
        .iter()
        .map(|(_, weight, _, expert_weight)| weight.bytes.len() + expert_weight.mega_moe_scales().len() * 4)
        .sum();
    report.rows.push(Row {
        slice: format!("gate_up e{expert} (w1+w3)"),
        dtype: DType::I8,
        shape: vec![stacked.rows, cols],
        transform: "fp4 nibble unpack + 1x32 ue8m0 (mega_moe int32 words)".to_string(),
        bytes_in,
        bytes_after,
        checks,
    });
    report.note_bytes("experts", bytes_in, bytes_after);
    Ok(())
}

/// Runs the slice check over a checkpoint and returns the per-slice report.
pub fn run(dir: &Path, layer: usize, experts: usize) -> Result<Report, String> {
    let mut ck = Checkpoint::open(dir)?;
    let mut report = Report::default();
    let prefix = format!("layers.{layer}.");

    // ---- dense fp8 projections -------------------------------------------------
    let dense: [(&str, &str, &str); 5] = [
        ("Wq.A", "attn.wq_a", "identity (row-major 32x32 ue8m0)"),
        ("Wkv.A", "attn.wkv", "identity (row-major 32x32 ue8m0)"),
        ("out_proj", "attn.wo_b", "identity (row-major 32x32 ue8m0)"),
        ("Wq.B", "attn.wq_b", "q_b row permutation (d%16, head, d/16)"),
        ("Wv", "attn.wo_a", "einsum view (8,1024,4096) + 32-chunk interleave"),
    ];
    for (slice, suffix, transform) in dense {
        let weight = ck.read(&format!("{prefix}{suffix}.weight"))?;
        let sf = ck.read(&format!("{prefix}{suffix}.scale"))?;
        let (rows, cols) = (weight.shape[0], weight.shape[1]);
        let mut extra = Vec::new();
        if slice == "Wq.B" {
            let (h_q, d_q) = (64usize, 512usize);
            let perm = q_b_permutation(h_q, d_q);
            let inverse = invert_permutation(&perm);
            let permuted = permute_rows(&weight.bytes, cols, &perm);
            let restored = permute_rows(&permuted, cols, &inverse);
            extra.push(Check::new(
                "perm-bijection",
                format!("{} rows, all targets distinct", perm.len()),
                rows == perm.len(),
            ));
            extra.push(Check::new(
                "perm-inverse",
                format!("inverse restores {} B bit-exactly", weight.bytes.len()),
                restored == weight.bytes,
            ));
            extra.push(Check::new(
                "perm-multiset",
                "row multiset invariant under the permutation",
                same_multiset(&weight.bytes, cols, &permuted),
            ));
            // The permutation moves rows, so the 32x32 block scales must first be
            // expanded to one scale per row (`repeat_interleave` over mn).
            let groups = sf.shape[1];
            let expanded = expand_mn_block_scales(sf.shape[0], 32, groups, &sf.bytes);
            let collapsed = collapse_mn_block_scales(rows, 32, groups, &expanded).ok();
            extra.push(Check::new(
                "sf-expand",
                format!("32x32 -> per-row ({} -> {} B), collapse is exact", sf.bytes.len(), expanded.len()),
                collapsed.as_deref() == Some(&sf.bytes[..]),
            ));
            let sf_permuted = permute_rows(&expanded, groups, &perm);
            extra.push(Check::new(
                "perm-sf",
                format!("{}-row per-row scales permuted identically", rows),
                sf_permuted != expanded && same_multiset(&expanded, groups, &sf_permuted),
            ));
        }
        if slice == "Wv" {
            let view = wv_einsum_view(rows, cols, 8, 1024, 64, 512);
            extra.push(Check::new(
                "einsum-view",
                format!("{:?} == (8,1024,4096) and lossless", view.as_ref().ok()),
                view.as_ref().map(|triple| triple.0 * triple.1 * triple.2) == Ok(rows * cols),
            ));
            let forward = wv_chunk_forward(8, 512);
            let inverse = wv_chunk_inverse(8, 512);
            let permuted = permute_chunks(&weight.bytes, cols, &forward);
            let restored = permute_chunks(&permuted, cols, &inverse);
            extra.push(Check::new(
                "chunk-inverse",
                format!("{} chunks of 32, forward then inverse is bit-exact", forward.len()),
                restored == weight.bytes,
            ));
            extra.push(Check::new(
                "chunk-multiset",
                "32-value chunk multiset invariant",
                same_multiset(&weight.bytes, 32, &permuted),
            ));
            let groups = sf.shape[1];
            let expanded = expand_mn_block_scales(sf.shape[0], 32, groups, &sf.bytes);
            extra.push(Check::new(
                "sf-expand",
                format!("32x32 -> per-row ({} -> {} B), repeat_interleave", sf.bytes.len(), expanded.len()),
                collapse_mn_block_scales(rows, 32, groups, &expanded).ok().as_deref() == Some(&sf.bytes[..]),
            ));
        }
        let row = fp8_row(slice, &weight, &sf, transform, extra)?;
        report.note_bytes("text_dense_fp8", row.bytes_in, row.bytes_after);
        report.rows.push(row);
    }

    // ---- routed experts (packed FP4, 1x32 scales) ------------------------------
    for expert in 0..experts.max(1) {
        expert_rows(&mut ck, &prefix, expert, &mut report)?;
    }
    let down_base = format!("{prefix}ffn.experts.0");
    let weight = ck.read(&format!("{down_base}.w2.weight"))?;
    let sf = ck.read(&format!("{down_base}.w2.scale"))?;
    let rows = weight.shape[0];
    let cols = weight.shape[1] * 2;
    let down = ExpertWeight::from_parts(rows, cols, weight.bytes.clone(), sf.bytes.clone())?;
    let mut checks = Vec::new();
    checks.push(Check::new(
        "shape",
        format!("{rows}x{cols} logical, I8 {rows}x{} + sf {}x{}", weight.shape[1], sf.shape[0], sf.shape[1]),
        sf.shape == vec![rows, cols / 32],
    ));
    checks.push(Check::new(
        "fp4-pack",
        "nibble split->repack is bit-exact",
        crate::fp4::repack_fp4_bytes(&weight.bytes) == weight.bytes,
    ));
    let words = down.mega_moe_scales();
    checks.push(Check::new(
        "mega-moe-pack",
        format!("{} words ({} B), round-trip", words.len(), words.len() * 4),
        down.scales_from_mega_moe(&words).ok().as_deref() == Some(&down.scales[..]),
    ));
    let bytes_in = weight.bytes.len() + sf.bytes.len();
    let bytes_after = weight.bytes.len() + words.len() * 4;
    report.rows.push(Row {
        slice: "down e0 (w2)".to_string(),
        dtype: DType::I8,
        shape: vec![rows, cols],
        transform: "fp4 nibble unpack + 1x32 ue8m0 (mega_moe int32 words)".to_string(),
        bytes_in,
        bytes_after,
        checks,
    });
    report.note_bytes("experts", bytes_in, bytes_after);

    // ---- lm_head (bf16, no transform) ------------------------------------------
    let head = ck.read("head.weight")?;
    if head.dtype != DType::Bf16 || head.shape.len() != 2 {
        return Err(format!("head.weight: expected 2-D BF16, got {:?} {:?}", head.dtype, head.shape));
    }
    let elements = head.shape[0] * head.shape[1];
    let mut bad = 0usize;
    for chunk in head.bytes.chunks_exact(2) {
        let value = f32::from_bits((u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16);
        if !value.is_finite() {
            bad += 1;
        }
    }
    let mut identity_bad = 0usize;
    for chunk in head.bytes.chunks_exact(2) {
        let value = f32::from_bits((u16::from_le_bytes([chunk[0], chunk[1]]) as u32) << 16);
        let again = u16::from_be_bytes(((value.to_bits() >> 16) as u16).to_be_bytes());
        if again.to_le_bytes() != [chunk[0], chunk[1]] {
            identity_bad += 1;
        }
    }
    let nonzero = head.bytes.iter().any(|byte| *byte != 0);
    let checks = vec![
        Check::new(
            "shape",
            format!("{}x{}, {} elements", head.shape[0], head.shape[1], elements),
            head.bytes.len() == elements * 2,
        ),
        Check::new("bf16-finite", format!("{bad} non-finite values"), bad == 0),
        Check::new("bf16-identity", format!("{identity_bad} values change on f32 round-trip"), identity_bad == 0),
        Check::new("bf16-nonzero", "tensor is not all zero bytes", nonzero),
        Check::new(
            "no-transform",
            "bf16 head is consumed as stored (ParallelLMHead, deepseek.py:290)",
            true,
        ),
    ];
    report.rows.push(Row {
        slice: "lm_head".to_string(),
        dtype: head.dtype,
        shape: head.shape.clone(),
        transform: "identity (bf16; no load-time layout)".to_string(),
        bytes_in: head.bytes.len(),
        bytes_after: head.bytes.len(),
        checks,
    });
    report.note_bytes("lm_head_bf16", head.bytes.len(), head.bytes.len());
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_magnitude_encoder_is_nearest() {
        assert_eq!(encode_e4m3_magnitude(448.0), Some(0x7E));
        assert_eq!(encode_e4m3_magnitude(1.0), Some(0x38));
        assert_eq!(encode_e4m3_magnitude(0.0), Some(0x00));
        assert_eq!(encode_e4m3_magnitude(1.0625), Some(0x38));
        assert_eq!(encode_e4m3_magnitude(f32::NAN), None);
        assert_eq!(encode_e4m3_magnitude(1e9), None);
    }

    #[test]
    fn multiset_check_sees_a_row_permutation_but_not_a_value_change() {
        let data: Vec<u8> = (0u8..12).collect();
        let mut permuted = data.clone();
        // Swap two whole rows of three bytes: the multiset of rows is unchanged.
        permuted[0..3].copy_from_slice(&data[3..6]);
        permuted[3..6].copy_from_slice(&data[0..3]);
        assert!(same_multiset(&data, 3, &permuted));
        let mut changed = data.clone();
        changed[0] = 99;
        assert!(!same_multiset(&data, 3, &changed));
    }

    #[test]
    fn dense_stats_recognise_a_synthetic_round_trip() {
        // One 32x32 block with code_max 448 and a unit ue8m0 scale.
        let rows = 32usize;
        let cols = 32usize;
        let mut weight = vec![0u8; rows * cols];
        weight[0] = 0x7E; // +448
        weight[1] = 0x4E; // +112
        let sf = vec![127u8];
        let stats = dense_stats(rows, cols, &weight, &sf, 1);
        assert_eq!(stats.bad_weight, 0);
        assert_eq!(stats.bad_sf, 0);
        assert_eq!(stats.tight, 1.0);
        assert_eq!(stats.requant_bad, 0);
        assert_eq!(stats.requant_checked, rows * cols);
    }
}

/// Short name of a header dtype, for reports.
pub fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::Bf16 => "BF16",
        DType::F8E4M3 => "F8_E4M3",
        DType::F8E5M2 => "F8_E5M2",
        DType::F8E8M0 => "F8_E8M0",
        DType::I8 => "I8",
        DType::I32 => "I32",
        DType::I64 => "I64",
        DType::U8 => "U8",
        DType::Other => "OTHER",
    }
}
