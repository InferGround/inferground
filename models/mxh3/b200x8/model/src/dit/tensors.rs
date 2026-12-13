//! DiT checkpoint tensor contract -- slice P3.2-k (D3-a).
//!
//! # What this is
//!
//! The loader matches DiT tensors by EXACT checkpoint name
//! (`minimax_h3_transformer.py:1067-1103 (MiniMaxH3DiTModel.load_weights)`), so the
//! enumeration IS the contract:
//! Citations: every `minimax_h3_transformer.py:<line>` in PROSE here is VERIFIED against the
//! vendored revision and carries its symbol; a number inside a quoted C++ block is upstream's
//! own, verbatim. `scripts/mxh3/check-transformer-citations.py` is the gate (the inherited C++
//! numbers stay as the historical record in `scripts/mxh3/upstream/INTEGRITY.md`).
//! name -> shape -> fp32 flag, plus the derived `name -> shape -> byte interval`
//! table of the resident tensors.
//!
//! Porting baseline: `EnumerateMiniMaxH3DitTensors`
//! (`scripts/mxh3/upstream/cpp/minimax_h3.cpp:381-443`) and the Python host twin
//! `enumerate_dit_tensors` / the resident tensor table / `validate_dit_tensor_manifest`
//! (`scripts/mxh3/h3_ref_dit.py:246-334 (enumerate_dit_tensors)`,
//! `:358-377 (validate_dit_tensor_manifest)`).
//!
//! # The two contract facts
//!
//! 1. **Curve vs. time-embedder mutual exclusion** (`minimax_h3.cpp:392-402`;
//!    `test_minimax_h3.cpp:8087-8106`): a pruned checkpoint carries
//!    `adaln_t_table` INSTEAD of the four `time_embedder.*` tensors. A
//!    half-and-half manifest is a THIRD form and must be rejected loudly.
//! 2. **fp32 islands**
//!    (`minimax_h3_transformer.py:95-110 (MINIMAX_H3_FP32_PARAM_NAMES)`,
//!    `:111 (MINIMAX_H3_FP32_BUFFER_NAMES)`;
//!    `test_minimax_h3.cpp:6045-6053`): exactly 13 tensors are fp32; everything
//!    else is bf16-stored (contract C4). The byte table below is the C4 resident
//!    layout, `fp32_bytes`/`stream_bytes` per flag; block quantization is out of
//!    this slice's scope and is NOT modelled.

use crate::dit::DitArch;

/// `name -> shape -> fp32` for one DiT parameter/buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DitTensorSpec {
    /// Exact checkpoint name.
    pub name: String,
    /// Row-major shape; `[]` would denote a scalar (no DiT tensor is one).
    pub shape: Vec<i64>,
    /// Whether the tensor is an fp32 island (contract C4).
    pub fp32: bool,
}

/// One row of the resident `name -> shape -> byte interval` table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentTensorEntry {
    /// Exact checkpoint name.
    pub name: String,
    /// Row-major shape.
    pub shape: Vec<i64>,
    /// Whether the tensor is an fp32 island (contract C4).
    pub fp32: bool,
    /// `"f32"` or `"bf16"`.
    pub dtype: &'static str,
    /// Byte offset from the start of the resident layout.
    pub offset: i64,
    /// Byte length: `numel * (fp32_bytes | stream_bytes)`.
    pub length: i64,
}

/// The curve table that REPLACES the four time-embedder tensors in the pruned
/// form (`minimax_h3.cpp:395-396`).
pub const ADALN_TABLE_NAME: &str = "adaln_t_table";

/// The 13 fp32 islands
/// (`minimax_h3_transformer.py:95-110 (MINIMAX_H3_FP32_PARAM_NAMES)` plus
/// `:111 (MINIMAX_H3_FP32_BUFFER_NAMES)`), exactly the set
/// the upstream contract test asserts (`test_minimax_h3.cpp:6045-6053`).
pub const DIT_FP32_NAMES: [&str; 13] = [
    "video_patch_proj.weight",
    "video_patch_proj.bias",
    "audio_patch_proj.weight",
    "audio_patch_proj.bias",
    "time_embedder.proj_in.weight",
    "time_embedder.proj_in.bias",
    "time_embedder.proj_out.weight",
    "time_embedder.proj_out.bias",
    "final_layer.video_out.weight",
    "final_layer.video_out.bias",
    "final_layer.audio_out.weight",
    "final_layer.audio_out.bias",
    "rope.inv_freq",
];

/// The four time-embedder tensors the curve table replaces
/// (`h3_ref_dit.py:240-243 (dit_time_embed_tensor_names)`; `minimax_h3.cpp:398-401`).
pub const DIT_TIME_EMBED_TENSOR_NAMES: [&str; 4] = [
    "time_embedder.proj_in.weight",
    "time_embedder.proj_in.bias",
    "time_embedder.proj_out.weight",
    "time_embedder.proj_out.bias",
];

/// `numel(shape)`, with the empty shape meaning a scalar of one element.
pub fn numel(shape: &[i64]) -> i64 {
    shape.iter().product()
}

/// The shared attention+MLP push (`minimax_h3.cpp:405-415`).
fn push_attn_and_mlp(out: &mut Vec<DitTensorSpec>, prefix: &str, arch: &DitArch) {
    let inner = arch.inner();
    out.push(DitTensorSpec {
        name: format!("{prefix}.attn.qkv_proj.weight"),
        shape: vec![3 * inner, arch.hidden_size],
        fp32: false,
    });
    out.push(DitTensorSpec {
        name: format!("{prefix}.attn.q_norm.weight"),
        shape: vec![arch.attention_head_dim],
        fp32: false,
    });
    out.push(DitTensorSpec {
        name: format!("{prefix}.attn.k_norm.weight"),
        shape: vec![arch.attention_head_dim],
        fp32: false,
    });
    out.push(DitTensorSpec {
        name: format!("{prefix}.attn.out_proj.weight"),
        shape: vec![arch.hidden_size, inner],
        fp32: false,
    });
    // fc1 rows split evenly into [gate; up] at load
    // (`minimax_h3_transformer.py:1091-1099 (MiniMaxH3DiTModel.load_weights)`).
    out.push(DitTensorSpec {
        name: format!("{prefix}.mlp.fc1.weight"),
        shape: vec![2 * arch.ffn_hidden_size, arch.hidden_size],
        fp32: false,
    });
    out.push(DitTensorSpec {
        name: format!("{prefix}.mlp.fc2.weight"),
        shape: vec![arch.hidden_size, arch.ffn_hidden_size],
        fp32: false,
    });
}

/// `EnumerateMiniMaxH3DitTensors` (`minimax_h3.cpp:381-443`).
///
/// `adaln_curve_grid > 0` selects the pruned form: `adaln_t_table` replaces the
/// four time-embedder tensors. The two forms are mutually exclusive.
pub fn enumerate_dit_tensors(arch: &DitArch, adaln_curve_grid: i64) -> Vec<DitTensorSpec> {
    let video_patch_dim = arch.video_row_width();
    let hidden = arch.hidden_size;
    let mut out = vec![
        DitTensorSpec {
            name: "video_patch_proj.weight".to_string(),
            shape: vec![hidden, video_patch_dim],
            fp32: true,
        },
        DitTensorSpec {
            name: "video_patch_proj.bias".to_string(),
            shape: vec![hidden],
            fp32: true,
        },
        DitTensorSpec {
            name: "audio_patch_proj.weight".to_string(),
            shape: vec![hidden, arch.audio_latents_dim],
            fp32: true,
        },
        DitTensorSpec {
            name: "audio_patch_proj.bias".to_string(),
            shape: vec![hidden],
            fp32: true,
        },
        DitTensorSpec {
            name: "condition_proj.weight".to_string(),
            shape: vec![hidden, arch.text_dim],
            fp32: false,
        },
        DitTensorSpec {
            name: "condition_proj.bias".to_string(),
            shape: vec![hidden],
            fp32: false,
        },
    ];
    if adaln_curve_grid > 0 {
        out.push(DitTensorSpec {
            name: ADALN_TABLE_NAME.to_string(),
            shape: vec![adaln_curve_grid, arch.time_embed_dim],
            fp32: true,
        });
    } else {
        out.push(DitTensorSpec {
            name: "time_embedder.proj_in.weight".to_string(),
            shape: vec![arch.time_embed_hidden_size, arch.timestep_input_dim],
            fp32: true,
        });
        out.push(DitTensorSpec {
            name: "time_embedder.proj_in.bias".to_string(),
            shape: vec![arch.time_embed_hidden_size],
            fp32: true,
        });
        out.push(DitTensorSpec {
            name: "time_embedder.proj_out.weight".to_string(),
            shape: vec![arch.time_embed_dim, arch.time_embed_hidden_size],
            fp32: true,
        });
        out.push(DitTensorSpec {
            name: "time_embedder.proj_out.bias".to_string(),
            shape: vec![arch.time_embed_dim],
            fp32: true,
        });
    }
    out.push(DitTensorSpec {
        name: "rope.inv_freq".to_string(),
        shape: vec![arch.rope_inv_freq_len],
        fp32: true,
    });

    for i in 0..arch.token_refiner_num_layers {
        let prefix = format!("token_refiner.blocks.{i}");
        out.push(DitTensorSpec {
            name: format!("{prefix}.norm1.weight"),
            shape: vec![hidden],
            fp32: false,
        });
        out.push(DitTensorSpec {
            name: format!("{prefix}.norm2.weight"),
            shape: vec![hidden],
            fp32: false,
        });
        push_attn_and_mlp(&mut out, &prefix, arch);
    }
    out.push(DitTensorSpec {
        name: "token_refiner.final_norm.weight".to_string(),
        shape: vec![hidden],
        fp32: false,
    });

    for i in 0..arch.num_layers {
        let prefix = format!("blocks.{i}");
        out.push(DitTensorSpec {
            name: format!("{prefix}.norm1.weight"),
            shape: vec![hidden],
            fp32: false,
        });
        out.push(DitTensorSpec {
            name: format!("{prefix}.norm2.weight"),
            shape: vec![hidden],
            fp32: false,
        });
        push_attn_and_mlp(&mut out, &prefix, arch);
        out.push(DitTensorSpec {
            name: format!("{prefix}.adaln_proj.linear.weight"),
            shape: vec![arch.adaln_out_features(), arch.time_embed_dim],
            fp32: false,
        });
        out.push(DitTensorSpec {
            name: format!("{prefix}.adaln_proj.linear.bias"),
            shape: vec![arch.adaln_out_features()],
            fp32: false,
        });
    }

    out.push(DitTensorSpec {
        name: "final_layer.norm.weight".to_string(),
        shape: vec![hidden],
        fp32: false,
    });
    out.push(DitTensorSpec {
        name: "final_layer.adaln_proj.linear.weight".to_string(),
        shape: vec![arch.final_adaln_out_features(), arch.time_embed_dim],
        fp32: false,
    });
    out.push(DitTensorSpec {
        name: "final_layer.adaln_proj.linear.bias".to_string(),
        shape: vec![arch.final_adaln_out_features()],
        fp32: false,
    });
    out.push(DitTensorSpec {
        name: "final_layer.video_out.weight".to_string(),
        shape: vec![video_patch_dim, hidden],
        fp32: true,
    });
    out.push(DitTensorSpec {
        name: "final_layer.video_out.bias".to_string(),
        shape: vec![video_patch_dim],
        fp32: true,
    });
    out.push(DitTensorSpec {
        name: "final_layer.audio_out.weight".to_string(),
        shape: vec![arch.audio_latents_dim, hidden],
        fp32: true,
    });
    out.push(DitTensorSpec {
        name: "final_layer.audio_out.bias".to_string(),
        shape: vec![arch.audio_latents_dim],
        fp32: true,
    });
    out
}

/// The resident `name -> shape -> byte interval` layout (the C1 load layout; ported from the twin's tensor-table helper at
/// `h3_ref_dit.py:337-355`).
///
/// fp32 islands are `fp32_bytes` wide, the bf16-resident stream is
/// `stream_bytes` wide (C4); quantization is out of scope.
pub fn resident_tensor_table(
    arch: &DitArch,
    adaln_curve_grid: i64,
    fp32_bytes: i64,
    stream_bytes: i64,
) -> Vec<ResidentTensorEntry> {
    let mut table = Vec::new();
    let mut offset = 0_i64;
    for spec in enumerate_dit_tensors(arch, adaln_curve_grid) {
        let length = numel(&spec.shape) * if spec.fp32 { fp32_bytes } else { stream_bytes };
        table.push(ResidentTensorEntry {
            name: spec.name,
            shape: spec.shape,
            fp32: spec.fp32,
            dtype: if spec.fp32 { "f32" } else { "bf16" },
            offset,
            length,
        });
        offset += length;
    }
    table
}

/// `validate_dit_tensor_manifest` (`h3_ref_dit.py:358-377 (validate_dit_tensor_manifest)`).
///
/// Returns `None` when `names` is a valid checkpoint manifest, else a
/// human-readable rejection reason. The two stop conditions are:
///
/// 1. the curve table and the four time-embedder tensors are mutually exclusive
///    (`test_minimax_h3.cpp:8087-8106`); a partial time embedder is rejected too;
/// 2. names are unique.
pub fn validate_dit_tensor_manifest(names: &[&str]) -> Option<String> {
    let mut duplicates: Vec<&str> = Vec::new();
    for (i, name) in names.iter().enumerate() {
        if names[..i].contains(name) && !duplicates.contains(name) {
            duplicates.push(name);
        }
    }
    if !duplicates.is_empty() {
        duplicates.sort_unstable();
        return Some(format!("duplicate tensor names: {duplicates:?}"));
    }
    let has_curve = names.contains(&ADALN_TABLE_NAME);
    let present: Vec<&str> = DIT_TIME_EMBED_TENSOR_NAMES
        .iter()
        .copied()
        .filter(|name| names.contains(name))
        .collect();
    if has_curve && !present.is_empty() {
        return Some(format!(
            "curve table and time embedder are mutually exclusive (both {present:?} present)"
        ));
    }
    if !has_curve && !present.is_empty() && present.len() != DIT_TIME_EMBED_TENSOR_NAMES.len() {
        return Some(format!("partial time embedder: {present:?}"));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(specs: &[DitTensorSpec]) -> Vec<&str> {
        specs.iter().map(|s| s.name.as_str()).collect()
    }

    #[test]
    fn reduced_geometry_enumerates_exactly_47_tensors() {
        let arch = DitArch::reduced();
        let specs = enumerate_dit_tensors(&arch, 0);
        assert_eq!(specs.len(), 47);
        // 6 heads + 4 time embedder + 1 rope + refiner (2 norms + 6 attn/mlp
        // + 1 final norm) + 2 blocks x 10 + final layer 7.
        assert_eq!(6 + 4 + 1 + 9 + 20 + 7, 47);
    }

    #[test]
    fn fp32_islands_are_exactly_the_frozen_thirteen() {
        let arch = DitArch::reduced();
        let specs = enumerate_dit_tensors(&arch, 0);
        let mut fp32: Vec<&str> = specs
            .iter()
            .filter(|s| s.fp32)
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(fp32.len(), 13);
        // The enumeration appends `rope.inv_freq` right after the time embedder
        // while the frozen constant lists it last, so the contract is set
        // equality (cases.py:1015-1016 (_curve_prop_constructed_model)).
        let mut expected = DIT_FP32_NAMES.to_vec();
        fp32.sort_unstable();
        expected.sort_unstable();
        assert_eq!(fp32, expected);
    }

    #[test]
    fn pinned_shapes_match_the_contract_test() {
        let arch = DitArch::reduced();
        let specs = enumerate_dit_tensors(&arch, 0);
        let inner = arch.inner();
        let find = |name: &str| specs.iter().find(|s| s.name == name).expect("tensor");
        assert_eq!(
            find("blocks.0.attn.qkv_proj.weight").shape,
            vec![3 * inner, 64]
        );
        assert_eq!(find("blocks.0.attn.qkv_proj.weight").shape, vec![192, 64]);
        assert_eq!(find("blocks.0.mlp.fc1.weight").shape, vec![256, 64]);
        assert_eq!(find("blocks.0.mlp.fc2.weight").shape, vec![64, 128]);
        assert_eq!(find("condition_proj.weight").shape, vec![64, 24]);
        assert_eq!(find("final_layer.video_out.weight").shape, vec![32, 64]);
        assert_eq!(find("final_layer.audio_out.weight").shape, vec![6, 64]);
        assert_eq!(find("final_layer.video_out.bias").shape, vec![32]);
    }

    #[test]
    fn curve_and_time_embedder_are_mutually_exclusive() {
        let arch = DitArch::reduced();
        let unpruned = enumerate_dit_tensors(&arch, 0);
        let curve = enumerate_dit_tensors(&arch, 1025);
        let names_unpruned = names(&unpruned);
        let names_curve = names(&curve);

        assert_eq!(curve.len(), 44);
        assert_eq!(unpruned.len() - 4 + 1, curve.len());

        let time_in_unpruned: Vec<&str> = names_unpruned
            .iter()
            .copied()
            .filter(|n| n.starts_with("time_embedder."))
            .collect();
        assert_eq!(time_in_unpruned.len(), 4);
        assert!(!names_unpruned.contains(&ADALN_TABLE_NAME));
        assert!(names_curve.contains(&ADALN_TABLE_NAME));
        assert!(!names_curve.iter().any(|n| n.starts_with("time_embedder.")));

        let table = curve.iter().find(|s| s.name == ADALN_TABLE_NAME).unwrap();
        assert_eq!(table.shape, vec![1025, 32]);
        assert!(table.fp32);

        assert!(validate_dit_tensor_manifest(&names_unpruned).is_none());
        assert!(validate_dit_tensor_manifest(&names_curve).is_none());
    }

    #[test]
    fn byte_table_is_contiguous_and_complete() {
        let arch = DitArch::reduced();
        let table = resident_tensor_table(&arch, 0, 4, 2);
        assert_eq!(table.len(), 47);
        let mut expected_offset = 0_i64;
        for entry in &table {
            assert_eq!(entry.offset, expected_offset, "{} offset", entry.name);
            assert_eq!(
                entry.length,
                numel(&entry.shape) * if entry.fp32 { 4 } else { 2 },
                "{} length",
                entry.name
            );
            assert_eq!(entry.dtype, if entry.fp32 { "f32" } else { "bf16" });
            expected_offset += entry.length;
        }
        assert_eq!(expected_offset, 443_488);

        let curve = resident_tensor_table(&arch, 1025, 4, 2);
        assert_eq!(curve.len(), 44);
        let curve_total = curve.last().unwrap().offset + curve.last().unwrap().length;
        assert_eq!(curve_total, 562_016);
    }

    #[test]
    fn byte_table_rejects_a_half_and_half_manifest() {
        // Mutation C (negative_test.py:93-108 (main)): the curve enumeration ALSO lists
        // a time-embedder tensor -> a THIRD form that must be rejected.
        let arch = DitArch::reduced();
        let curve = enumerate_dit_tensors(&arch, 1025);
        let mut half: Vec<&str> = names(&curve);
        half.push("time_embedder.proj_in.weight");
        let reason = validate_dit_tensor_manifest(&half).expect("must reject");
        assert!(reason.contains("mutually exclusive"), "{reason}");

        // A partial time embedder is rejected as well.
        let partial = ["condition_proj.weight", "time_embedder.proj_in.weight"];
        assert!(validate_dit_tensor_manifest(&partial).is_some());

        // Duplicate names are rejected.
        let unpruned = enumerate_dit_tensors(&arch, 0);
        let mut duplicated: Vec<&str> = names(&unpruned);
        duplicated.push("rope.inv_freq");
        let reason = validate_dit_tensor_manifest(&duplicated).expect("must reject");
        assert!(reason.contains("duplicate"), "{reason}");
    }

    #[test]
    fn byte_table_is_not_symmetric_under_the_curve_form() {
        // The byte interval is what makes the "wrong form" visible at load: the
        // curve table is [1025, 32] fp32 (131200 B), the four replaced tensors
        // are smaller. This pins the direction of the difference.
        let arch = DitArch::reduced();
        let unpruned = resident_tensor_table(&arch, 0, 4, 2);
        let curve = resident_tensor_table(&arch, 1025, 4, 2);
        let total = |t: &[ResidentTensorEntry]| {
            let last = t.last().unwrap();
            last.offset + last.length
        };
        assert!(total(&curve) > total(&unpruned));
        let table_bytes = curve
            .iter()
            .find(|e| e.name == ADALN_TABLE_NAME)
            .unwrap()
            .length;
        assert_eq!(table_bytes, 1025 * 32 * 4);
    }
}
