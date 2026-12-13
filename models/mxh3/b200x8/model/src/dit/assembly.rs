//! Assemble [`DitWeights`] from the native checkpoint's shard set.
//!
//! # What this is
//!
//! [`crate::dit::tensors::enumerate_dit_tensors`] is the ported `MiniMaxH3`
//! enumeration (`minimax_h3.cpp:381-443`): one entry per checkpoint tensor, with
//! the arch-derived torch-order shape. This module uses it as the ONLY name map --
//! there is no second table here to drift. Two guards keep it honest:
//!
//! 1. every enumerated name must pass [`validate_dit_tensor_manifest`], so a typo
//!    cannot silently address a tensor the shipped file does not have;
//! 2. every read tensor's shape must equal the enumerated shape, so a
//!    wrong-shaped tensor is refused BY NAME.
//!
//! # The folds
//!
//! The C1 load-time fold ([`reorder_grouped_qkv`]) exists for the artifact's
//! per-query-group `[q, k, v]` row order. The native checkpoint does NOT use that
//! order: it stores `qkv_proj` as `[q_all | k_all | v_all]` directly (S6 measured
//! raw-vs-folded cosine; see [`crate::dit::st_weights`]). [`LoadOptions::skip_qkv_reorder`]
//! is therefore ON for every native load, and OFF is kept as the defect arm the
//! tests use to show the fold really does move bytes.
//!
//! `fc1` needs no fold: the forward reads its two row halves as gate and up
//! (`mlp_forward`, `minimax_h3.cpp:294-311`), so the checkpoint order is already
//! the resident order -- but the halves are NOT interchangeable, which is why
//! [`LoadOptions::swap_gate_up`] is a caught defect rather than a rewrite.
//!
//! bf16 rounding is deliberately NOT done here: it is the activation-side policy
//! the caller applies ([`DitWeights::round_stored_bf16`]), so the loader stays a
//! pure name -> bytes -> f32 map.

use crate::dit::forward::{
    DitAdaln, DitAttention, DitBlock, DitLinear, DitMlp, DitRefinerBlock, DitWeights,
};
use crate::dit::tensors::{enumerate_dit_tensors, validate_dit_tensor_manifest};
use crate::dit::weights::reorder_grouped_qkv;
use crate::dit::DitArch;
use crate::parallel;
use crate::safetensors::{bf16_to_f32, StDtype};
use crate::safetensors_sharded::ShardedStore;

/// Deliberately-wrong loader wiring. Every field is `false` in the reference
/// behaviour; the tests push each wrong COMPOSITION through the very same loader
/// and show the bytes move.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadOptions {
    /// Store `qkv_proj` in the artifact's grouped row order (apply the fold).
    pub skip_qkv_reorder: bool,
    /// Swap the two row halves of `mlp.fc1` (gate and up).
    pub swap_gate_up: bool,
    /// Read the token refiner's tensors from the main `blocks.<i>` names.
    pub refiner_from_blocks: bool,
    /// Compute `rope.inv_freq` from the arch instead of reading the tensor.
    pub recompute_inv_freq: bool,
}

impl LoadOptions {
    /// True when the option set can only be exercised, not observed, at the
    /// fixture this lane ships: the fixture's `rope.inv_freq` IS the arch's
    /// closed form, so recomputing it cannot move a byte. Registered as a
    /// judgement-power boundary, never as a rewrite that "cannot matter".
    pub fn is_nondisc(&self) -> bool {
        self.recompute_inv_freq
            && !self.skip_qkv_reorder
            && !self.swap_gate_up
            && !self.refiner_from_blocks
    }
}

/// The `rope.inv_freq` values `DitWeights::for_arch` uses
/// (`h3_ref_dit.py:491-493 (RefDiT.__init__)`): `10000 ** (-(2i)/(2L))` for `i in 0..L`.
pub fn arch_inv_freq(arch: &DitArch) -> Vec<f32> {
    let length = arch.rope_inv_freq_len.max(1);
    (0..length)
        .map(|i| {
            let exponent = -(2.0 * i as f64) / (2.0 * length as f64);
            10000.0_f64.powf(exponent) as f32
        })
        .collect()
}

/// Swap the two halves of a fused `[2*ffn, in]` row block.
///
/// The `swap_gate_up` defect in isolation, so it can be unit tested without a
/// checkpoint. The forward computes `silu(rows[0..ffn]) * rows[ffn..2*ffn]`, so the
/// two halves are not interchangeable.
pub fn swap_row_halves(
    values: &[f32],
    rows: usize,
    in_features: usize,
) -> Result<Vec<f32>, String> {
    if rows == 0 || in_features == 0 || !rows.is_multiple_of(2) {
        return Err(format!(
            "swap_row_halves: {rows} rows of {in_features} cannot be split in half"
        ));
    }
    if values.len() != rows * in_features {
        return Err(format!(
            "swap_row_halves: {} elements, want {rows} x {in_features}",
            values.len()
        ));
    }
    let half = rows / 2 * in_features;
    let mut out = Vec::with_capacity(values.len());
    out.extend_from_slice(&values[half..]);
    out.extend_from_slice(&values[..half]);
    Ok(out)
}

/// The name a logical tensor is actually read from under `options`.
///
/// Pure, so the `refiner_from_blocks` defect is unit testable: it rewrites
/// `token_refiner.blocks.<i>.<rest>` to `blocks.<i>.<rest>`, which addresses a
/// real tensor of the same shape and therefore cannot be caught by a shape check.
pub fn resolve_tensor_name(name: &str, options: LoadOptions) -> String {
    if !options.refiner_from_blocks {
        return name.to_string();
    }
    let Some(rest) = name.strip_prefix("token_refiner.blocks.") else {
        return name.to_string();
    };
    let Some((index, tail)) = rest.split_once('.') else {
        return name.to_string();
    };
    format!("blocks.{index}.{tail}")
}

/// The enumerated tensor names with their torch-order shapes, in enumeration
/// order. The fixture writer and the checkers both key off this list.
pub fn enumerated_tensor_names(arch: &DitArch) -> Vec<(String, Vec<usize>)> {
    enumerate_dit_tensors(arch, 0)
        .into_iter()
        .map(|spec| {
            (
                spec.name,
                spec.shape.into_iter().map(|d| d as usize).collect(),
            )
        })
        .collect()
}

struct Loader<'a> {
    store: &'a ShardedStore,
    arch: &'a DitArch,
    options: LoadOptions,
}

impl Loader<'_> {
    /// The native checkpoint's path: the shard already stores the LOGICAL shape and a
    /// float dtype, so there is no transposed dims rewrite -- but the shape still has
    /// to equal what the arch enumerates, and a non-float dtype is loud.
    fn tensor(&self, name: &str) -> Result<Vec<f32>, String> {
        let expected: Vec<usize> = enumerate_dit_tensors(self.arch, 0)
            .into_iter()
            .find(|spec| spec.name == name)
            .ok_or_else(|| {
                format!("dit weights: {name} is not part of this arch's tensor enumeration")
            })?
            .shape
            .into_iter()
            .map(|dim| dim as usize)
            .collect();
        let tensor = self.store.read(name)?;
        if tensor.shape != expected {
            return Err(format!(
                "dit weights: {name} is stored as {:?} but this arch wants {expected:?}",
                tensor.shape
            ));
        }
        let values: Vec<f32> = match tensor.dtype {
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
                    "dit weights: {name} is stored as {other:?}; the native checkpoint is F32/BF16 only"
                ))
            }
        };
        Ok(values)
    }

    /// Load a logical tensor through the option rewrites.
    fn resolve(&self, name: &str) -> Result<Vec<f32>, String> {
        self.tensor(&resolve_tensor_name(name, self.options))
    }

    fn linear(&self, name: &str, bias: bool) -> Result<DitLinear, String> {
        let weight = self.resolve(&format!("{name}.weight"))?;
        let bias = if bias {
            Some(self.resolve(&format!("{name}.bias"))?)
        } else {
            None
        };
        Ok(DitLinear { weight, bias })
    }

    fn attention(&self, prefix: &str) -> Result<DitAttention, String> {
        let raw = self.resolve(&format!("{prefix}.attn.qkv_proj.weight"))?;
        let arch = self.arch;
        let (groups, head_dim, hidden) = (
            arch.num_attention_heads,
            arch.attention_head_dim,
            arch.hidden_size,
        );
        let want = (groups * 3 * head_dim * hidden) as usize;
        if raw.len() != want {
            return Err(format!(
                "dit weights: {prefix}.attn.qkv_proj.weight has {} elements, want {want}",
                raw.len()
            ));
        }
        let weight = if self.options.skip_qkv_reorder {
            raw
        } else {
            reorder_grouped_qkv(&raw, groups, 1, head_dim, hidden)
        };
        Ok(DitAttention {
            qkv_proj: DitLinear { weight, bias: None },
            q_norm: self.resolve(&format!("{prefix}.attn.q_norm.weight"))?,
            k_norm: self.resolve(&format!("{prefix}.attn.k_norm.weight"))?,
            out_proj: self.linear(&format!("{prefix}.attn.out_proj"), false)?,
        })
    }

    fn mlp(&self, prefix: &str) -> Result<DitMlp, String> {
        let mut fc1 = self.resolve(&format!("{prefix}.mlp.fc1.weight"))?;
        if self.options.swap_gate_up {
            fc1 = swap_row_halves(
                &fc1,
                (2 * self.arch.ffn_hidden_size) as usize,
                self.arch.hidden_size as usize,
            )?;
        }
        Ok(DitMlp {
            fc1: DitLinear {
                weight: fc1,
                bias: None,
            },
            fc2: self.linear(&format!("{prefix}.mlp.fc2"), false)?,
        })
    }

    fn weights(&self) -> Result<DitWeights, String> {
        let arch = self.arch;
        // Layers are INDEPENDENT of one another: layer `i`'s tensors are read only
        // from `i`'s own names and each tensor is a pure name -> bytes -> f32 map
        // with no cross-tensor reduction. So the layer chains can be built on
        // separate cores and reassembled in the enumeration's own order, which
        // makes the loaded table byte-identical to the serial one (the same
        // argument the whole slice rests on; see `crate::parallel`).
        let refiner_count = arch.token_refiner_num_layers.max(0) as usize;
        let refiner =
            parallel::map_indexed(refiner_count, |index| -> Result<DitRefinerBlock, String> {
                let i = index as i64;
                let prefix = format!("token_refiner.blocks.{i}");
                Ok(DitRefinerBlock {
                    norm1: self.resolve(&format!("{prefix}.norm1.weight"))?,
                    norm2: self.resolve(&format!("{prefix}.norm2.weight"))?,
                    attn: self.attention(&prefix)?,
                    mlp: self.mlp(&prefix)?,
                })
            })
            .into_iter()
            .collect::<Result<Vec<_>, String>>()?;
        let block_count = arch.num_layers.max(0) as usize;
        let blocks = parallel::map_indexed(block_count, |index| -> Result<DitBlock, String> {
            let i = index as i64;
            let prefix = format!("blocks.{i}");
            Ok(DitBlock {
                norm1: self.resolve(&format!("{prefix}.norm1.weight"))?,
                norm2: self.resolve(&format!("{prefix}.norm2.weight"))?,
                attn: self.attention(&prefix)?,
                mlp: self.mlp(&prefix)?,
                adaln: DitAdaln {
                    linear: self.linear(&format!("{prefix}.adaln_proj.linear"), true)?,
                },
            })
        })
        .into_iter()
        .collect::<Result<Vec<_>, String>>()?;
        let inv_freq = if self.options.recompute_inv_freq {
            arch_inv_freq(arch)
        } else {
            self.resolve("rope.inv_freq")?
        };
        Ok(DitWeights {
            video_patch_proj: self.linear("video_patch_proj", true)?,
            audio_patch_proj: self.linear("audio_patch_proj", true)?,
            condition_proj: self.linear("condition_proj", true)?,
            time_proj_in: self.linear("time_embedder.proj_in", true)?,
            time_proj_out: self.linear("time_embedder.proj_out", true)?,
            inv_freq,
            refiner,
            refiner_final_norm: self.resolve("token_refiner.final_norm.weight")?,
            blocks,
            final_norm: self.resolve("final_layer.norm.weight")?,
            final_adaln: DitAdaln {
                linear: self.linear("final_layer.adaln_proj.linear", true)?,
            },
            video_out: self.linear("final_layer.video_out", true)?,
            audio_out: self.linear("final_layer.audio_out", true)?,
        })
    }
}

/// Assemble the weight table from the native checkpoint's shard set.
pub(crate) fn dit_weights_from_store(
    store: &ShardedStore,
    arch: &DitArch,
    options: LoadOptions,
) -> Result<DitWeights, String> {
    let specs = enumerate_dit_tensors(arch, 0);
    let names: Vec<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
    if let Some(problem) = validate_dit_tensor_manifest(&names) {
        return Err(format!(
            "dit weights: this arch's tensor enumeration is invalid: {problem}"
        ));
    }
    Loader {
        store,
        arch,
        options,
    }
    .weights()
}

fn linear_fields(prefix: &str, linear: &DitLinear, bias: bool, out: &mut Vec<(String, Vec<f32>)>) {
    out.push((format!("{prefix}.weight"), linear.weight.clone()));
    if bias {
        out.push((
            format!("{prefix}.bias"),
            linear.bias.clone().unwrap_or_default(),
        ));
    }
}

fn attention_fields(prefix: &str, attn: &DitAttention, out: &mut Vec<(String, Vec<f32>)>) {
    linear_fields(
        &format!("{prefix}.attn.qkv_proj"),
        &attn.qkv_proj,
        false,
        out,
    );
    out.push((format!("{prefix}.attn.q_norm.weight"), attn.q_norm.clone()));
    out.push((format!("{prefix}.attn.k_norm.weight"), attn.k_norm.clone()));
    linear_fields(
        &format!("{prefix}.attn.out_proj"),
        &attn.out_proj,
        false,
        out,
    );
}

/// Every loaded tensor under its checkpoint name, in the enumeration's order.
///
/// The evidence drivers dump these as `.npy` and the synthetic test recomputes
/// each one from the fixture independently. The names come from the same format!
/// calls the loader uses, so a field can neither be missed nor double-counted: the
/// unit test asserts this list's names equal the enumeration exactly.
pub fn field_dump(weights: &DitWeights) -> Vec<(String, Vec<f32>)> {
    let mut out: Vec<(String, Vec<f32>)> = Vec::new();
    linear_fields(
        "video_patch_proj",
        &weights.video_patch_proj,
        true,
        &mut out,
    );
    linear_fields(
        "audio_patch_proj",
        &weights.audio_patch_proj,
        true,
        &mut out,
    );
    linear_fields("condition_proj", &weights.condition_proj, true, &mut out);
    linear_fields(
        "time_embedder.proj_in",
        &weights.time_proj_in,
        true,
        &mut out,
    );
    linear_fields(
        "time_embedder.proj_out",
        &weights.time_proj_out,
        true,
        &mut out,
    );
    out.push(("rope.inv_freq".to_string(), weights.inv_freq.clone()));
    for (i, layer) in weights.refiner.iter().enumerate() {
        let prefix = format!("token_refiner.blocks.{i}");
        out.push((format!("{prefix}.norm1.weight"), layer.norm1.clone()));
        out.push((format!("{prefix}.norm2.weight"), layer.norm2.clone()));
        attention_fields(&prefix, &layer.attn, &mut out);
        linear_fields(
            &format!("{prefix}.mlp.fc1"),
            &layer.mlp.fc1,
            false,
            &mut out,
        );
        linear_fields(
            &format!("{prefix}.mlp.fc2"),
            &layer.mlp.fc2,
            false,
            &mut out,
        );
    }
    out.push((
        "token_refiner.final_norm.weight".to_string(),
        weights.refiner_final_norm.clone(),
    ));
    for (i, layer) in weights.blocks.iter().enumerate() {
        let prefix = format!("blocks.{i}");
        out.push((format!("{prefix}.norm1.weight"), layer.norm1.clone()));
        out.push((format!("{prefix}.norm2.weight"), layer.norm2.clone()));
        attention_fields(&prefix, &layer.attn, &mut out);
        linear_fields(
            &format!("{prefix}.mlp.fc1"),
            &layer.mlp.fc1,
            false,
            &mut out,
        );
        linear_fields(
            &format!("{prefix}.mlp.fc2"),
            &layer.mlp.fc2,
            false,
            &mut out,
        );
        linear_fields(
            &format!("{prefix}.adaln_proj.linear"),
            &layer.adaln.linear,
            true,
            &mut out,
        );
    }
    out.push((
        "final_layer.norm.weight".to_string(),
        weights.final_norm.clone(),
    ));
    linear_fields(
        "final_layer.adaln_proj.linear",
        &weights.final_adaln.linear,
        true,
        &mut out,
    );
    linear_fields("final_layer.video_out", &weights.video_out, true, &mut out);
    linear_fields("final_layer.audio_out", &weights.audio_out, true, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dit::forward::DitWeights;

    #[test]
    fn the_field_dump_is_the_enumeration() {
        let arch = DitArch::reduced();
        let weights = DitWeights::for_arch(&arch);
        let dumped: Vec<String> = field_dump(&weights).into_iter().map(|(n, _)| n).collect();
        let enumerated: Vec<String> = enumerate_dit_tensors(&arch, 0)
            .into_iter()
            .map(|spec| spec.name)
            .collect();
        assert_eq!(dumped, enumerated);
        assert_eq!(dumped.len(), 47);
    }

    #[test]
    fn the_refiner_rewrite_addresses_the_main_blocks() {
        let options = LoadOptions {
            refiner_from_blocks: true,
            ..LoadOptions::default()
        };
        assert_eq!(
            resolve_tensor_name("token_refiner.blocks.0.mlp.fc1.weight", options),
            "blocks.0.mlp.fc1.weight"
        );
        assert_eq!(
            resolve_tensor_name("blocks.1.norm1.weight", options),
            "blocks.1.norm1.weight"
        );
        assert_eq!(
            resolve_tensor_name(
                "token_refiner.blocks.0.mlp.fc1.weight",
                LoadOptions::default()
            ),
            "token_refiner.blocks.0.mlp.fc1.weight"
        );
    }

    #[test]
    fn swapping_the_gate_up_halves_is_a_load_bearing_permutation() {
        let values: Vec<f32> = (0..8).map(|v| v as f32).collect();
        let swapped = swap_row_halves(&values, 4, 2).expect("swap");
        assert_eq!(swapped, vec![4.0, 5.0, 6.0, 7.0, 0.0, 1.0, 2.0, 3.0]);
        // Re-applying the swap is the identity, and the halves are not equal, so
        // consuming the wrong one changes `silu(gate) * up`.
        assert_eq!(swap_row_halves(&swapped, 4, 2).expect("swap"), values);
        let gate = &swapped[..4];
        let up = &swapped[4..];
        let lhs: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| crate::dit::adaln::silu(g) * u)
            .collect();
        let rhs: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| crate::dit::adaln::silu(u) * g)
            .collect();
        assert_ne!(lhs, rhs);
    }

    #[test]
    fn the_two_defect_switches_are_distinguishable() {
        assert!(LoadOptions {
            recompute_inv_freq: true,
            ..LoadOptions::default()
        }
        .is_nondisc());
        assert!(!LoadOptions {
            skip_qkv_reorder: true,
            ..LoadOptions::default()
        }
        .is_nondisc());
        assert!(!LoadOptions {
            swap_gate_up: true,
            ..LoadOptions::default()
        }
        .is_nondisc());
        assert!(!LoadOptions {
            refiner_from_blocks: true,
            ..LoadOptions::default()
        }
        .is_nondisc());
    }

    #[test]
    fn the_arch_inv_freq_is_the_closed_form() {
        let arch = DitArch::reduced();
        let inv = arch_inv_freq(&arch);
        assert_eq!(inv.len(), 2);
        assert!((inv[0] - 1.0).abs() < 1e-6, "{:?}", inv);
        assert!(inv[1] < 1.0 && inv[1] > 0.0, "{:?}", inv);
    }

    #[test]
    fn a_row_count_that_cannot_split_is_refused() {
        let error = swap_row_halves(&[0.0; 6], 3, 2).unwrap_err();
        assert!(error.contains("split in half"), "{error}");
    }
}
