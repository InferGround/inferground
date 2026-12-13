//! P4.2-a2: validate a loaded VAE `safetensors` file against the REAL checkpoint
//! manifest, and plan/apply the one load-time fold the audio side needs.
//!
//! # Why this exists
//!
//! Contract C1 reads the two VAEs straight from
//! `safetensors` and requires the load-time folds to be done AND detectable
//! (`:47-57`). Reading bytes is not enough: the loader has to know what the
//! checkpoint is supposed to contain, or a renamed/reshaped/mis-dtyped tensor is
//! a silent wrong-model decode. The authoritative tables are the vendored
//! manifests, transcribed into [`crate::vae::manifest`] by
//! `scripts/mxh3/gen_vae_manifest_rust.py`.
//!
//! What this module does, and what it deliberately does not:
//!
//! * [`check_against_manifest`] reports matched / missing / unexpected tensors
//!   and every dtype or shape disagreement, by NAME;
//! * [`weight_norm_fold_plan`] enumerates the `weight_g`/`weight_v` pairs the
//!   audio (DAC) file carries and validates the pairing contract -- `g` has one
//!   value per dim0 slice (`[C_out, 1, 1]`) while `v` is the full
//!   `[C_out, C_in, K]` direction tensor, which is why the fold reduces over
//!   every dim EXCEPT dim0 ([`crate::vae::vocoder::materialize_weight_norm`]);
//! * [`apply_weight_norm_fold`] performs that fold on a loaded tensor.
//!
//! The video (ViT3D) file carries NO `_g`/`_v` at all -- it is plain `F32`
//! weights -- and the plan says so instead of leaving the reader wondering.
//! Mapping the real NAMES onto the ported graph's bags is the next slice: this
//! one establishes the contract the mapping must satisfy.

use crate::safetensors::StFile;
use crate::vae::manifest::ManifestEntry;
use crate::vae::vocoder::materialize_weight_norm;

/// One tensor from the checkpoint, matched to its manifest entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestMatch {
    /// The checkpoint name.
    pub name: String,
    /// The on-disk dtype the file reports.
    pub dtype: String,
    /// The on-disk shape the file reports.
    pub shape: Vec<usize>,
}

/// The result of comparing a loaded file with a manifest.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ManifestReport {
    /// Tensors present in the file with a matching manifest entry and shape.
    pub matched: usize,
    /// Manifest names the file does not carry.
    pub missing: Vec<String>,
    /// File names the manifest does not carry.
    pub unexpected: Vec<String>,
    /// Names whose dtype or shape disagrees, as `name: detail`.
    pub mismatched: Vec<String>,
}

impl ManifestReport {
    /// True when the file is exactly the manifest.
    pub fn is_complete(&self) -> bool {
        self.missing.is_empty() && self.unexpected.is_empty() && self.mismatched.is_empty()
    }
}

/// Find a manifest entry by name.
pub fn lookup<'a>(manifest: &'a [ManifestEntry], name: &str) -> Option<&'a ManifestEntry> {
    manifest.iter().find(|entry| entry.name == name)
}

/// Compare a loaded file against a manifest, by name, dtype and shape.
pub fn check_against_manifest(manifest: &[ManifestEntry], file: &StFile) -> ManifestReport {
    let mut report = ManifestReport::default();
    for entry in manifest {
        match file.tensor(entry.name) {
            None => report.missing.push(entry.name.to_string()),
            Some(tensor) => {
                let mut problems = Vec::new();
                if tensor.dtype.name() != entry.dtype {
                    problems.push(format!(
                        "dtype {} != manifest {}",
                        tensor.dtype.name(),
                        entry.dtype
                    ));
                }
                if tensor.shape != entry.shape {
                    problems.push(format!(
                        "shape {:?} != manifest {:?}",
                        tensor.shape, entry.shape
                    ));
                }
                if problems.is_empty() {
                    report.matched += 1;
                } else {
                    report
                        .mismatched
                        .push(format!("{}: {}", entry.name, problems.join("; ")));
                }
            }
        }
    }
    let known: Vec<&str> = manifest.iter().map(|entry| entry.name).collect();
    for name in file.names() {
        if !known.contains(&name) {
            report.unexpected.push(name.to_string());
        }
    }
    report
}

/// One `weight_g`/`weight_v` pair and the tensor it materialises.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldSpec {
    /// The magnitude tensor's name (`<target>.weight_g`).
    pub g: String,
    /// The direction tensor's name (`<target>.weight_v`).
    pub v: String,
    /// The materialised weight's name (`<target>.weight`).
    pub out: String,
    /// The dim0 size the fold reduces over (one `g` value per slice).
    pub dim0: usize,
}

/// Enumerate and validate the audio file's weight-norm folds.
///
/// The contract, checked here rather than assumed:
///   * every `<target>.weight_g` has a `<target>.weight_v`;
///   * `g` carries exactly `v.shape[0]` values and is `[C_out, 1, 1]` shaped
///     (its trailing dims are 1);
///   * the video manifest carries no such pair (plain `F32` weights).
pub fn weight_norm_fold_plan(manifest: &[ManifestEntry]) -> Result<Vec<FoldSpec>, String> {
    let mut g_entries: Vec<&ManifestEntry> = manifest
        .iter()
        .filter(|entry| entry.name.ends_with(".weight_g"))
        .collect();
    g_entries.sort_by(|a, b| a.name.cmp(b.name));
    let mut specs = Vec::new();
    for g in g_entries {
        // `<target>.weight_g` -> the materialised name is the same string with
        // the two-character `_g` suffix removed (`<target>.weight`).
        let out = g.name[..g.name.len() - 2].to_string();
        let v_name = format!("{out}_v");
        let v = lookup(manifest, &v_name).ok_or_else(|| {
            format!(
                "weight-norm: {} has no matching {} (a half pair would fold silently)",
                g.name, v_name
            )
        })?;
        let dim0 = v.shape.first().copied().unwrap_or(0);
        if g.shape.first().copied() != Some(dim0) {
            return Err(format!(
                "weight-norm: {} has shape {:?} but {} has dim0 {}",
                g.name, g.shape, v_name, dim0
            ));
        }
        if g.shape.len() > 1 && g.shape[1..].iter().any(|dim| *dim != 1) {
            return Err(format!(
                "weight-norm: {} shape {:?} is not [C_out, 1, ...]",
                g.name, g.shape
            ));
        }
        specs.push(FoldSpec {
            g: g.name.to_string(),
            v: v_name,
            out,
            dim0,
        });
    }
    Ok(specs)
}

/// Materialise one fold: `w = g * v / ||v||` over every dim except dim0.
pub fn apply_weight_norm_fold(
    file: &StFile,
    buf: &[u8],
    spec: &FoldSpec,
) -> Result<Vec<f32>, String> {
    let g = file.read_f32(buf, &spec.g)?;
    let v = file.read_f32(buf, &spec.v)?;
    if g.len() != spec.dim0 {
        return Err(format!(
            "weight-norm: {} has {} values, want {}",
            spec.g,
            g.len(),
            spec.dim0
        ));
    }
    if v.len() % spec.dim0 != 0 {
        return Err(format!(
            "weight-norm: {} has {} values, not a multiple of dim0 {}",
            spec.v,
            v.len(),
            spec.dim0
        ));
    }
    materialize_weight_norm(&g, &v, spec.dim0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae::manifest::{AUDIO_VAE_MANIFEST, VIDEO_VAE_MANIFEST};

    fn build(entries: &[(&str, &str, &[usize], usize)]) -> Vec<u8> {
        let mut header = String::from("{");
        let mut offset = 0usize;
        for (index, (name, dtype, shape, bytes)) in entries.iter().enumerate() {
            if index > 0 {
                header.push(',');
            }
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
                dims.join(","),
                offset + bytes
            ));
            offset += bytes;
        }
        header.push('}');
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.resize(8 + header.len() + offset, 0);
        out
    }

    fn tiny_manifest() -> &'static [ManifestEntry] {
        // A manifest with one good pair and one broken pair, for the negatives.
        &[
            ManifestEntry {
                name: "conv.weight_g",
                dtype: "F32",
                shape: &[2, 1],
            },
            ManifestEntry {
                name: "conv.weight_v",
                dtype: "F32",
                shape: &[2, 3],
            },
            ManifestEntry {
                name: "orphan.weight_g",
                dtype: "F32",
                shape: &[1, 1],
            },
        ]
    }

    #[test]
    fn the_real_manifests_are_the_pinned_checkpoints() {
        assert_eq!(VIDEO_VAE_MANIFEST.len(), 560);
        assert_eq!(AUDIO_VAE_MANIFEST.len(), 1087);
        let entry = lookup(VIDEO_VAE_MANIFEST, "decoder.norm_out.bias").expect("entry");
        assert_eq!(entry.dtype, "F32");
        assert_eq!(entry.shape, &[2048]);
        assert!(lookup(VIDEO_VAE_MANIFEST, "decoder.nope").is_none());
    }

    #[test]
    fn the_video_file_needs_no_weight_norm_fold_and_the_audio_file_has_172() {
        assert!(weight_norm_fold_plan(VIDEO_VAE_MANIFEST)
            .expect("plan")
            .is_empty());
        let plan = weight_norm_fold_plan(AUDIO_VAE_MANIFEST).expect("plan");
        assert_eq!(plan.len(), 172);
        let conv_pre = plan
            .iter()
            .find(|spec| spec.out == "decoder.conv_pre.weight")
            .expect("conv_pre");
        assert_eq!(conv_pre.g, "decoder.conv_pre.weight_g");
        assert_eq!(conv_pre.v, "decoder.conv_pre.weight_v");
        assert_eq!(conv_pre.dim0, 1024);
    }

    #[test]
    fn an_unpaired_or_misshaped_weight_norm_is_an_error() {
        let broken = tiny_manifest();
        let error = weight_norm_fold_plan(broken).unwrap_err();
        assert!(error.contains("orphan.weight_g"), "{error}");
    }

    #[test]
    fn check_reports_matched_missing_unexpected_and_mismatched() {
        // One manifest tensor present and correct, one present with the wrong
        // shape, and one extra file tensor.
        let buf = build(&[
            ("decoder.norm_out.bias", "F32", &[2048], 8192),
            ("decoder.norm_out.weight", "F32", &[8], 32),
            ("extra.tensor", "F32", &[1], 4),
        ]);
        let file = StFile::parse(&buf).expect("parse");
        let report = check_against_manifest(VIDEO_VAE_MANIFEST, &file);
        assert_eq!(report.matched, 1);
        assert_eq!(report.mismatched.len(), 1);
        assert!(report.mismatched[0].contains("decoder.norm_out.weight"));
        assert!(report.mismatched[0].contains("shape"));
        assert_eq!(report.unexpected, vec!["extra.tensor"]);
        // 558 of the 560 manifest tensors are absent from this tiny file.
        assert_eq!(report.missing.len(), 558);
        assert!(!report.is_complete());
    }

    #[test]
    fn a_dtype_disagreement_is_reported_by_name() {
        let buf = build(&[("decoder.norm_out.bias", "F16", &[2048], 4096)]);
        let file = StFile::parse(&buf).expect("parse");
        let report = check_against_manifest(VIDEO_VAE_MANIFEST, &file);
        assert_eq!(report.matched, 0);
        assert!(report.mismatched[0].contains("dtype F16 != manifest F32"));
    }

    #[test]
    fn the_fold_matches_the_shared_weight_norm_materialiser() {
        // g = [2, 1], v = [[1,0,0],[0,3,4]] as [2,3]; the fold reduces over the
        // trailing dims, so row 0 has norm 1 and row 1 has norm 5.
        let mut buf = build(&[
            ("conv.weight_g", "F32", &[2, 1], 8),
            ("conv.weight_v", "F32", &[2, 3], 24),
        ]);
        let base = buf.len() - 32;
        for (index, value) in [2.0f32, 1.0].iter().enumerate() {
            buf[base + index * 4..base + index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        let v = [1.0f32, 0.0, 0.0, 0.0, 3.0, 4.0];
        for (index, value) in v.iter().enumerate() {
            let at = base + 8 + index * 4;
            buf[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        let file = StFile::parse(&buf).expect("parse");
        let spec = FoldSpec {
            g: "conv.weight_g".to_string(),
            v: "conv.weight_v".to_string(),
            out: "conv.weight".to_string(),
            dim0: 2,
        };
        let folded = apply_weight_norm_fold(&file, &buf, &spec).expect("fold");
        let direct = materialize_weight_norm(&[2.0, 1.0], &v, 2).expect("direct");
        assert_eq!(folded, direct);
        assert_eq!(folded.len(), 6);
        // Per-slice norms: 2/1 and 1/5.
        assert!((folded[0] - 2.0).abs() < 1e-9);
        assert!((folded[3] - 0.0).abs() < 1e-9);
        assert!((folded[4] - 0.6).abs() < 1e-6);
        assert!((folded[5] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn a_short_g_or_a_ragged_v_is_an_error() {
        let buf = build(&[
            ("conv.weight_g", "F32", &[1, 1], 4),
            ("conv.weight_v", "F32", &[2], 7),
        ]);
        let file = StFile::parse(&buf);
        // The file itself is malformed (7 bytes is not 2 x F32), so the parse
        // must already fail rather than the fold.
        assert!(file.is_err());
    }
}
