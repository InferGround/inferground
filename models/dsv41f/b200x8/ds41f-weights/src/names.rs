//! HF tensor name to internal module name.
//!
//! Port of DeepInfer `774ce24` `deepinfer/hugging_face/names.py`. The tables in
//! `tables.rs` and the oracle cases are generated from that source; this module
//! only holds the control flow, so a mismatch shows up as a failing oracle test.
//!
//! Two rules are structural rather than tabular, because the upstream load path
//! derives them from the config or from a second table:
//!
//! * `X.scale` is the companion of `X.weight`; it keeps the value tensor's
//!   internal prefix (`weights.py::scale_name`).
//! * routed experts `ffn.experts.{e}.w{1,3}` -> `experts.linear1`,
//!   `w2` -> `experts.linear2`, aggregated per layer
//!   (`weights.py::_scan_expert_coverage`).

use crate::tables::{
    HF_TO_EMBED_SUFFIX, HF_TO_HEAD_SUFFIX, HF_TO_MODEL_SUFFIX, HF_TO_MTP_FIRST, HF_TO_MTP_LAST,
    ROUTED_EXPERT_SUFFIX, UNSHIFTED_ONLY_SUFFIX, VISION_PREFIX, VISION_RENAME,
};

/// Layer layout the map needs: backbone depth and MTP draft depth.
///
/// MTP extras belong to the first / last draft block only, so the map cannot
/// name them without knowing how many blocks the model has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub n_layer: usize,
    pub n_mtp: usize,
}

impl Layout {
    pub fn new(n_layer: usize, n_mtp: usize) -> Self {
        Self { n_layer, n_mtp }
    }

    /// Internal module slot of MTP block `mtp` (0-based).
    pub fn mtp_module(&self, mtp: usize) -> usize {
        self.n_layer + 2 + mtp
    }

    pub fn is_first_mtp(&self, mtp: usize) -> bool {
        mtp == 0
    }

    pub fn is_last_mtp(&self, mtp: usize) -> bool {
        self.n_mtp > 0 && mtp + 1 == self.n_mtp
    }
}

fn lookup<'a>(table: &'a [(&'a str, &'a str)], key: &str) -> Option<&'a str> {
    table
        .iter()
        .find(|(name, _)| *name == key)
        .map(|(_, value)| *value)
}

/// How an HF name reached its internal name. The audit uses this to separate
/// tensors that the map names explicitly from those that only survive the
/// pass-through fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchKind {
    /// An explicit table entry.
    Exact,
    /// A vision name expanded by `VISION_PREFIX` (with optional rename).
    Vision,
    /// A `layers.*` / `mtp.*` suffix the tables do not know.
    Passthrough,
    /// An MTP embedding/head stored once in the backbone.
    Tied,
    /// Not an HF weight name this map recognises.
    Unmapped,
}

/// One mapping decision, including which table produced it.
#[derive(Debug, Clone)]
pub struct Mapping {
    pub internal: Option<String>,
    pub kind: MatchKind,
    pub table: Option<&'static str>,
    pub key: Option<String>,
}

impl Mapping {
    fn unmapped() -> Self {
        Self { internal: None, kind: MatchKind::Unmapped, table: None, key: None }
    }

    fn tied() -> Self {
        Self { internal: None, kind: MatchKind::Tied, table: None, key: None }
    }

    fn exact(internal: String, table: &'static str, key: impl Into<String>) -> Self {
        Self {
            internal: Some(internal),
            kind: MatchKind::Exact,
            table: Some(table),
            key: Some(key.into()),
        }
    }

    fn passthrough(internal: String, key: impl Into<String>) -> Self {
        Self {
            internal: Some(internal),
            kind: MatchKind::Passthrough,
            table: None,
            key: Some(key.into()),
        }
    }
}

/// Vision tensors are renamed first, then the prefix is expanded.
fn vision_to_model(name: &str) -> Option<(String, &'static str)> {
    let mut renamed = name.to_string();
    for (model_form, hf_form) in VISION_RENAME {
        if renamed.contains(hf_form) {
            renamed = renamed.replace(hf_form, model_form);
            break;
        }
    }
    for (model_prefix, hf_prefix) in VISION_PREFIX {
        if let Some(rest) = renamed.strip_prefix(hf_prefix) {
            return Some((format!("{model_prefix}{rest}"), hf_prefix));
        }
    }
    None
}

/// `ffn.experts.{e}.w{1,2,3}.{weight,scale}` -> (`linear{1,2}`, which).
fn routed_expert(suffix: &str) -> Option<(String, &'static str)> {
    let rest = suffix.strip_prefix("ffn.experts.")?;
    let (expert, tail) = rest.split_once('.')?;
    expert.parse::<usize>().ok()?;
    let (which, extension) = tail.split_once('.')?;
    if !matches!(extension, "weight" | "scale") {
        return None;
    }
    let (which, family) =
        ROUTED_EXPERT_SUFFIX.iter().find(|(key, _)| *key == which).copied()?;
    Some((format!("experts.{family}.{extension}"), which))
}

/// The HF suffix that identifies a base table rule, used for rule hit counting.
/// Layer and expert indices collapse so one row covers the whole family.
fn suffix_key(name: &str) -> String {
    let mut suffix = name;
    for prefix in ["layers.", "mtp."] {
        if let Some(rest) = name.strip_prefix(prefix) {
            if let Some((index, tail)) = rest.split_once('.') {
                if index.parse::<usize>().is_ok() {
                    suffix = tail;
                }
            }
        }
    }
    if let Some(rest) = suffix.strip_prefix("ffn.experts.") {
        if let Some((expert, tail)) = rest.split_once('.') {
            if expert.parse::<usize>().is_ok() {
                return format!("ffn.experts.E.{tail}");
            }
        }
    }
    suffix.to_string()
}

/// Classification without the scale-companion rule.
fn classify_base(name: &str, layout: Layout) -> Mapping {
    if let Some((mapped, prefix)) = vision_to_model(name) {
        return Mapping {
            internal: Some(mapped),
            kind: MatchKind::Vision,
            table: Some("vision_prefix"),
            key: Some(prefix.to_string()),
        };
    }
    if let Some(suffix) = lookup(HF_TO_EMBED_SUFFIX, name) {
        return Mapping::exact(
            format!("module.module.0.{suffix}"),
            "embed_suffix",
            name,
        );
    }
    if let Some(suffix) = lookup(HF_TO_HEAD_SUFFIX, name) {
        return Mapping::exact(
            format!("module.module.{}.{suffix}", layout.n_layer + 1),
            "head_suffix",
            name,
        );
    }
    if let Some(rest) = name.strip_prefix("layers.") {
        let Some((index, suffix)) = rest.split_once('.') else {
            return Mapping::unmapped();
        };
        let Ok(layer) = index.parse::<usize>() else {
            return Mapping::unmapped();
        };
        if let Some(mapped) = lookup(HF_TO_MODEL_SUFFIX, suffix) {
            return Mapping::exact(
                format!("module.module.{}.{mapped}", layer + 1),
                "layer_suffix",
                suffix,
            );
        }
        if let Some((mapped, which)) = routed_expert(suffix) {
            return Mapping::exact(
                format!("module.module.{}.{mapped}", layer + 1),
                "expert_rule",
                which,
            );
        }
        return Mapping::passthrough(
            format!("module.module.{}.{suffix}", layer + 1),
            suffix,
        );
    }
    if let Some(rest) = name.strip_prefix("mtp.") {
        let Some((index, suffix)) = rest.split_once('.') else {
            return Mapping::unmapped();
        };
        let Ok(mtp) = index.parse::<usize>() else {
            return Mapping::unmapped();
        };
        let module = layout.mtp_module(mtp);
        if suffix == "embed.weight" || suffix == "head.weight" {
            return Mapping::tied();
        }
        if UNSHIFTED_ONLY_SUFFIX.contains(&suffix) {
            return Mapping::unmapped();
        }
        if let Some(extra) = lookup(HF_TO_MTP_FIRST, suffix) {
            return if layout.is_first_mtp(mtp) {
                Mapping::exact(format!("module.module.{module}.{extra}"), "mtp_first", suffix)
            } else {
                Mapping::unmapped()
            };
        }
        if let Some(extra) = lookup(HF_TO_MTP_LAST, suffix) {
            return if layout.is_last_mtp(mtp) {
                Mapping::exact(format!("module.module.{module}.{extra}"), "mtp_last", suffix)
            } else {
                Mapping::unmapped()
            };
        }
        if let Some(mapped) = lookup(HF_TO_MODEL_SUFFIX, suffix) {
            return Mapping::exact(
                format!("module.module.{module}.block.{mapped}"),
                "layer_suffix",
                suffix,
            );
        }
        if let Some((mapped, which)) = routed_expert(suffix) {
            return Mapping::exact(
                format!("module.module.{module}.block.{mapped}"),
                "expert_rule",
                which,
            );
        }
        return Mapping::passthrough(
            format!("module.module.{module}.block.{suffix}"),
            suffix,
        );
    }
    Mapping::unmapped()
}

/// Re-points a mapping at the `.scale` companion of the same parameter.
fn scale_companion(base: Mapping, scale_hf_name: &str) -> Mapping {
    match base.kind {
        MatchKind::Unmapped => Mapping::unmapped(),
        MatchKind::Tied => Mapping::tied(),
        MatchKind::Passthrough => {
            let internal = base.internal.unwrap_or_default();
            let internal = match internal.strip_suffix(".weight") {
                Some(stem) => format!("{stem}.scale"),
                None => format!("{internal}.scale"),
            };
            Mapping::passthrough(internal, suffix_key(scale_hf_name))
        }
        MatchKind::Exact | MatchKind::Vision => {
            let internal = base.internal.unwrap_or_default();
            let internal = match internal.strip_suffix(".weight") {
                Some(stem) => format!("{stem}.scale"),
                None => format!("{internal}.scale"),
            };
            Mapping::exact(internal, "scale_companion", suffix_key(scale_hf_name))
        }
    }
}

/// Classifies one HF weight name and returns the internal name when one exists.
///
/// Unknown suffixes under `layers.*` / `mtp.*` are passed through unchanged, so
/// the parameter container decides whether to accept them. `MatchKind` marks
/// those cases so a caller can treat them as a mapping gap.
pub fn classify(hf_name: &str, layout: Layout) -> Mapping {
    let name = hf_name.strip_prefix("model.").unwrap_or(hf_name);
    if let Some(stem) = name.strip_suffix(".scale") {
        let base = classify_base(&format!("{stem}.weight"), layout);
        return scale_companion(base, name);
    }
    classify_base(name, layout)
}

/// Maps one HF weight name to one internal name; `None` means "no global item".
pub fn hf_to_model(hf_name: &str, layout: Layout) -> Option<String> {
    classify(hf_name, layout).internal
}

/// True when an HF name is an MTP tensor stored once in the backbone (tied).
pub fn is_tied_mtp(hf_name: &str) -> bool {
    let name = hf_name.strip_prefix("model.").unwrap_or(hf_name);
    let Some(rest) = name.strip_prefix("mtp.") else {
        return false;
    };
    let Some((_, suffix)) = rest.split_once('.') else {
        return false;
    };
    suffix == "embed.weight" || suffix == "head.weight"
}

/// FP8 scale companion of a weight: `X.weight` -> `X.scale`.
pub fn scale_name(hf_name: &str) -> String {
    match hf_name.strip_suffix(".weight") {
        Some(stem) => format!("{stem}.scale"),
        None => format!("{hf_name}.scale"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::ORACLE;

    fn layout() -> Layout {
        Layout::new(40, 3)
    }

    #[test]
    fn table_sizes_match_the_pinned_source() {
        assert_eq!(HF_TO_MODEL_SUFFIX.len(), 33);
        assert_eq!(HF_TO_EMBED_SUFFIX.len(), 4);
        assert_eq!(HF_TO_HEAD_SUFFIX.len(), 2);
        assert_eq!(HF_TO_MTP_FIRST.len(), 2);
        assert_eq!(HF_TO_MTP_LAST.len(), 4);
        assert_eq!(ROUTED_EXPERT_SUFFIX.len(), 3);
        assert_eq!(UNSHIFTED_ONLY_SUFFIX.len(), 3);
        assert_eq!(VISION_PREFIX.len(), 2);
        assert_eq!(VISION_RENAME.len(), 7);
    }

    #[test]
    fn matches_the_oracle_on_every_case() {
        let mut checked = 0usize;
        for (input, expected) in ORACLE {
            let got = hf_to_model(input, layout());
            assert_eq!(
                got.as_deref(),
                *expected,
                "mismatch for {input:?}: got {got:?}, expected {expected:?}"
            );
            checked += 1;
        }
        assert_eq!(checked, ORACLE.len());
        assert!(checked >= 140, "oracle shrank to {checked} cases");
    }

    #[test]
    fn unknown_names_are_rejected_not_guessed() {
        assert_eq!(hf_to_model("garbage", layout()), None);
        assert_eq!(hf_to_model("embed.weight.weight", layout()), None);
    }

    #[test]
    fn tied_mtp_embeddings_are_absent() {
        assert_eq!(hf_to_model("mtp.0.embed.weight", layout()), None);
        assert_eq!(hf_to_model("mtp.0.head.weight", layout()), None);
    }

    #[test]
    fn scale_name_strips_only_a_weight_suffix() {
        assert_eq!(scale_name("layers.0.attn.wq_a.weight"), "layers.0.attn.wq_a.scale");
        assert_eq!(scale_name("layers.0.attn.wq_a.bias"), "layers.0.attn.wq_a.bias.scale");
    }

    /// The real checkpoint names the vision tower `vision.*` and the projector
    /// `aligner.*`; the internal names are the `vision_pipeline` prefixes.
    #[test]
    fn vision_names_expand_to_the_pipeline_prefixes() {
        assert_eq!(
            hf_to_model("vision.norm.weight", layout()).as_deref(),
            Some("vision_pipeline.aligner.visual_encoder.fc_norm.weight")
        );
        assert_eq!(
            hf_to_model("vision.blocks.0.attn.wqkv.weight", layout()).as_deref(),
            Some("vision_pipeline.aligner.visual_encoder.blocks.0.attn.qkv.weight")
        );
        assert_eq!(
            hf_to_model("aligner.w1.weight", layout()).as_deref(),
            Some("vision_pipeline.aligner.aligner.layers.0.weight")
        );
        assert_eq!(
            classify("vision.blocks.3.attn.wo.bias", layout()).kind,
            MatchKind::Vision
        );
    }

    #[test]
    fn classify_separates_tables_from_the_fallback() {
        assert_eq!(classify("layers.0.attn.wq_a.weight", layout()).kind, MatchKind::Exact);
        assert_eq!(classify("layers.0.attn.wq_a.scale", layout()).kind, MatchKind::Exact);
        assert_eq!(classify("mtp.0.main_proj.scale", layout()).kind, MatchKind::Exact);
        assert_eq!(classify("mtp.0.embed.weight", layout()).kind, MatchKind::Tied);
        assert_eq!(classify("garbage", layout()).kind, MatchKind::Unmapped);
        assert_eq!(classify("layers.0.foo.scale", layout()).kind, MatchKind::Passthrough);
    }

    /// The old fallback named a scale after the raw HF suffix
    /// (`module.module.1.attn.wkv.scale`), which is not a parameter of the
    /// container. Every real scale must now land on its weight's prefix.
    #[test]
    fn scales_never_fall_back_to_the_raw_suffix() {
        assert_eq!(
            hf_to_model("layers.0.attn.wkv.scale", layout()).as_deref(),
            Some("module.module.1.self_attn.Wkv.A.scale")
        );
        assert_eq!(
            hf_to_model("layers.0.ffn.experts.7.w2.scale", layout()).as_deref(),
            Some("module.module.1.experts.linear2.scale")
        );
        assert_eq!(
            hf_to_model("mtp.0.main_proj.scale", layout()).as_deref(),
            Some("module.module.42.projection.scale")
        );
        assert_ne!(
            hf_to_model("layers.0.attn.wkv.scale", layout()).as_deref(),
            Some("module.module.1.attn.wkv.scale"),
            "regressed to the pass-through suffix"
        );
    }

    /// Routed experts aggregate per layer; upstream reaches the same names
    /// through `_scan_expert_coverage`, not through `hf_to_model`.
    #[test]
    fn routed_experts_merge_into_linear1_and_linear2() {
        assert_eq!(
            hf_to_model("layers.0.ffn.experts.0.w1.weight", layout()).as_deref(),
            Some("module.module.1.experts.linear1.weight")
        );
        assert_eq!(
            hf_to_model("layers.0.ffn.experts.0.w3.weight", layout()).as_deref(),
            Some("module.module.1.experts.linear1.weight")
        );
        assert_eq!(
            hf_to_model("layers.0.ffn.experts.0.w2.weight", layout()).as_deref(),
            Some("module.module.1.experts.linear2.weight")
        );
        assert_eq!(
            hf_to_model("mtp.2.ffn.experts.128.w1.weight", layout()).as_deref(),
            Some("module.module.44.block.experts.linear1.weight")
        );
    }

    /// The first / last MTP block split is config-driven; a middle block that
    /// claims a first/last extra is rejected instead of inventing a slot.
    #[test]
    fn mtp_extras_belong_to_the_first_and_last_block_only() {
        assert_eq!(
            hf_to_model("mtp.0.main_proj.weight", layout()).as_deref(),
            Some("module.module.42.projection.weight")
        );
        assert_eq!(
            hf_to_model("mtp.2.norm.weight", layout()).as_deref(),
            Some("module.module.44.shared_head.norm.weight")
        );
        assert_eq!(hf_to_model("mtp.1.main_proj.weight", layout()), None);
        assert_eq!(hf_to_model("mtp.1.norm.weight", layout()), None);
        assert_eq!(hf_to_model("mtp.2.main_proj.weight", layout()), None);
        assert_eq!(hf_to_model("mtp.0.norm.weight", layout()), None);
        // A single-block model owns both ends.
        assert_eq!(
            hf_to_model("mtp.0.norm.weight", Layout::new(40, 1)).as_deref(),
            Some("module.module.42.shared_head.norm.weight")
        );
    }

    /// Shifted checkpoints have no HC head parameters (`hc.py::HCHead`).
    #[test]
    fn hc_head_tensors_are_rejected_not_passed_through() {
        assert_eq!(hf_to_model("hc_head_base", layout()), None);
        assert_eq!(classify("mtp.1.hc_head_fn", layout()).kind, MatchKind::Unmapped);
        assert_eq!(classify("layers.4.hc_head_scale", layout()).kind, MatchKind::Passthrough);
    }
}
