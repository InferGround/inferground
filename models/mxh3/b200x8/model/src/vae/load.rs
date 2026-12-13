//! P4.3-c: build the graph's weight bags from the REAL checkpoint files.
//!
//! # What this adds over the a3 mapper
//!
//! `vae::mapper` answers "how is a local bag key spelled in the checkpoint and
//! what has to be folded on the way in", given a list of local keys. This module
//! supplies that list the only way that cannot drift: it asks the SAME builder
//! the graph consumes (`video_vae_decoder_bag_for`, `audio_decoder_bag_for`,
//! `audio_encoder_bag_for`) for its key set and shapes, then maps exactly those
//! keys out of the file. So a loaded bag is guaranteed to carry the key set and
//! the shapes the ported modules read -- and a checkpoint that disagrees is
//! refused BY NAME instead of being silently defaulted.
//!
//! # Why the manifest is a parameter
//!
//! The production caller passes the real `VIDEO_VAE_MANIFEST` /
//! `AUDIO_VAE_MANIFEST` (transcribed from the vendored `.inc` headers and gated
//! by `reports/mxh3/p4.2-a2-manifest/`). The evidence driver passes a synthetic
//! manifest for a reduced geometry, so the same code path can be exercised
//! end-to-end without a 9 GB fixture. Nothing here assumes the manifest is
//! `'static`, and nothing here writes a second name table: every checkpoint name
//! comes from [`crate::vae::mapper::resolve`] against the manifest it is given.

use crate::safetensors::StFile;
use crate::vae::loader::lookup;
use crate::vae::manifest::ManifestEntry;
use crate::vae::mapper::{map_into_bag_half, resolve_half, Half, Resolved};
use crate::vae::tensors::TensorBag;
use crate::vae::weights::{
    audio_decoder_bag_for, audio_encoder_bag_for, video_vae_decoder_bag_for,
    video_vae_decoder_shapes, video_vae_decoder_subset_bag, AudioDecoderCfg, AudioEncoderCfg,
    VideoVaeDecoderCfg,
};

/// How a checkpoint shape can be read as the graph's shape (P4.3-e).
///
/// The checkpoint stores some tensors with singleton axes the graph drops:
/// `decoder.register_tokens` is `[1, 4, 2048]` on disk and `[4, 2048]` in the
/// graph, and the audio encoder's Snake alphas are `[1, C, 1]` against `[C]`.
/// Both carry exactly the same elements, so the loader reads the payload under
/// the graph's shape instead of refusing a file that is correct.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShapeAgreement {
    /// The checkpoint's shape already IS the graph's shape.
    Exact,
    /// The checkpoint carries extra singleton axes at `dropped`; removing them
    /// yields the graph's shape exactly, with the same element count.
    Reduced {
        /// The axis positions removed, in ascending order.
        dropped: Vec<usize>,
    },
    /// No reduction of the checkpoint's shape reaches the graph's shape.
    Disagree,
}

/// The rank policy the loader applies, so the evidence driver can drive the
/// WRONG policies through the very same code path (P4.3-e).
///
/// [`LoadPolicy::Reference`] is the production policy. The others exist to show
/// that each clause of it is load-bearing:
///
/// * `AlwaysSqueeze` drops every singleton axis first, which corrupts a grouped
///   convolution whose graph shape legitimately KEEPS a leading 1
///   (`conv_post.weight` is `[1, 8, 7]` on both sides);
/// * `NeverSqueeze` refuses a file that is merely spelled with the checkpoint's
///   outer axes;
/// * `StripLeadingOnly` is the naive "slice off a batch axis" rule and cannot
///   reach a graph shape that also drops a TRAILING singleton (`[1, C, 1]`);
/// * `LastSubset` prefers the last valid axis subset over the first; measured
///   verdict-neutral because every shipped key has at most one valid subset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadPolicy {
    /// EXACT FIRST, then drop singleton axes from the checkpoint shape.
    Reference,
    /// Drop every singleton axis, even when the shape already matches.
    AlwaysSqueeze,
    /// Never drop anything; a rank mismatch is a refusal.
    NeverSqueeze,
    /// Only a LEADING singleton axis may be dropped.
    StripLeadingOnly,
    /// Like `Reference`, but prefer the last valid axis subset.
    LastSubset,
}

/// The singleton-axis subsets of `positions` of size `need`, in ascending order.
fn subsets(positions: &[usize], need: usize) -> Vec<Vec<usize>> {
    if need == 0 {
        return vec![Vec::new()];
    }
    if positions.len() < need {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut current = Vec::new();
    fn walk(
        positions: &[usize],
        need: usize,
        start: usize,
        current: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if current.len() == need {
            out.push(current.clone());
            return;
        }
        for index in start..positions.len() {
            current.push(positions[index]);
            walk(positions, need, index + 1, current, out);
            current.pop();
        }
    }
    walk(positions, need, 0, &mut current, &mut out);
    out
}

/// Decide whether `checkpoint` can be read as `graph` under `policy`.
///
/// EXACT MATCH COMES FIRST: a shape that already equals the graph's is accepted
/// untouched, which is exactly what keeps `conv_post.weight`'s `[1, 8, 7]` (a
/// grouped convolution, a leading 1 on both sides) from being squeezed into
/// `[8, 7]`. Only when the shapes differ do we drop singleton axes from the
/// CHECKPOINT shape, and the remainder must equal the graph's shape exactly and
/// the element counts must agree, so no value is ever invented or dropped.
pub fn shape_agreement(
    graph: &[usize],
    checkpoint: &[usize],
    policy: LoadPolicy,
) -> ShapeAgreement {
    let singleton_positions = |shape: &[usize]| -> Vec<usize> {
        shape
            .iter()
            .enumerate()
            .filter(|(_, dim)| **dim == 1)
            .map(|(index, _)| index)
            .collect()
    };
    if policy == LoadPolicy::AlwaysSqueeze {
        let dropped = singleton_positions(checkpoint);
        if dropped.is_empty() {
            return if checkpoint == graph {
                ShapeAgreement::Exact
            } else {
                ShapeAgreement::Disagree
            };
        }
        let reduced: Vec<usize> = checkpoint
            .iter()
            .enumerate()
            .filter(|(index, _)| !dropped.contains(index))
            .map(|(_, dim)| *dim)
            .collect();
        return if reduced == graph {
            ShapeAgreement::Reduced { dropped }
        } else {
            ShapeAgreement::Disagree
        };
    }
    if checkpoint == graph {
        return ShapeAgreement::Exact;
    }
    if policy == LoadPolicy::NeverSqueeze {
        return ShapeAgreement::Disagree;
    }
    if crate::vae::tensors::numel(graph).ok() != crate::vae::tensors::numel(checkpoint).ok() {
        return ShapeAgreement::Disagree;
    }
    let Some(need) = checkpoint.len().checked_sub(graph.len()) else {
        return ShapeAgreement::Disagree;
    };
    if need == 0 {
        return ShapeAgreement::Disagree;
    }
    let candidates: Vec<usize> = match policy {
        LoadPolicy::StripLeadingOnly => singleton_positions(checkpoint)
            .into_iter()
            .filter(|index| *index == 0)
            .collect(),
        _ => singleton_positions(checkpoint),
    };
    let mut found: Vec<ShapeAgreement> = Vec::new();
    for subset in subsets(&candidates, need) {
        let reduced: Vec<usize> = checkpoint
            .iter()
            .enumerate()
            .filter(|(index, _)| !subset.contains(index))
            .map(|(_, dim)| *dim)
            .collect();
        if reduced == graph {
            found.push(ShapeAgreement::Reduced { dropped: subset });
        }
    }
    match policy {
        LoadPolicy::LastSubset => found.pop().unwrap_or(ShapeAgreement::Disagree),
        _ => found.into_iter().next().unwrap_or(ShapeAgreement::Disagree),
    }
}

/// Human-readable account of the reduction a policy tried (P4.3-e).
///
/// It is part of the refusal, so a reader sees WHAT was attempted and not only
/// that the key did not fit.
pub fn describe_reduction(graph: &[usize], checkpoint: &[usize], policy: LoadPolicy) -> String {
    let singles: Vec<usize> = checkpoint
        .iter()
        .enumerate()
        .filter(|(_, dim)| **dim == 1)
        .map(|(index, _)| index)
        .collect();
    let ranks = format!(
        "graph rank {} vs checkpoint rank {}",
        graph.len(),
        checkpoint.len()
    );
    match policy {
        LoadPolicy::AlwaysSqueeze => {
            let reduced: Vec<usize> = checkpoint.iter().copied().filter(|dim| *dim != 1).collect();
            format!(
                "always-squeeze dropped the singleton axes {singles:?} leaving {reduced:?}, which is not {graph:?}"
            )
        }
        LoadPolicy::NeverSqueeze => {
            format!("never-squeeze allows no reduction; singleton axes at {singles:?}, {ranks}")
        }
        LoadPolicy::StripLeadingOnly => format!(
            "strip-leading-only may drop axis 0 only; singleton axes at {singles:?}, {ranks}"
        ),
        _ => format!(
            "dropping the {} extra rank(s) from the singleton axes {singles:?} never yields {graph:?}",
            checkpoint.len().saturating_sub(graph.len())
        ),
    }
}

/// One key's shape verdict against the manifest (P4.3-d, policy-aware in P4.3-e).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapeVerdict {
    /// The bag key the graph reads.
    pub key: String,
    /// The shape the graph reads.
    pub graph: Vec<usize>,
    /// The shape the checkpoint manifest implies for that key, or `None` when
    /// nothing in the manifest resolves to it at all.
    ///
    /// For a direct tensor this is the entry's shape; for a weight-norm pair it
    /// is the `_v` entry's shape, which is what the fold produces.
    pub manifest: Option<Vec<usize>>,
    /// The rank policy this verdict was taken under.
    pub policy: LoadPolicy,
}

impl ShapeVerdict {
    /// How the checkpoint's shape can be read as the graph's (P4.3-e).
    pub fn agreement(&self) -> ShapeAgreement {
        match self.manifest.as_deref() {
            Some(manifest) => shape_agreement(&self.graph, manifest, self.policy),
            None => ShapeAgreement::Disagree,
        }
    }

    /// True when the key can be read as the graph reads it: exactly, or after
    /// dropping the checkpoint's extra singleton axes.
    pub fn agrees(&self) -> bool {
        !matches!(self.agreement(), ShapeAgreement::Disagree)
    }

    /// True only when no reduction was needed.
    pub fn is_exact(&self) -> bool {
        matches!(self.agreement(), ShapeAgreement::Exact)
    }
}

/// The shape the manifest implies for one local bag key, in one file half.
fn manifest_shape_for(manifest: &[ManifestEntry], half: Half, local: &str) -> Option<Vec<usize>> {
    match resolve_half(manifest, half, local) {
        Ok(Resolved::Direct { name }) => lookup(manifest, name.as_str()).map(|e| e.shape.to_vec()),
        Ok(Resolved::WeightNorm { v, .. }) => {
            lookup(manifest, v.as_str()).map(|e| e.shape.to_vec())
        }
        Err(_) => None,
    }
}

/// Compare every shape the graph reads against the checkpoint manifest.
///
/// This is a pure metadata comparison: it allocates no weight data, so the
/// SHIPPED 9.7 GB video decoder is judged by the same function as a 16-wide gate
/// geometry. It is the judgement P4.3-c could only report as a coverage count:
/// names resolving is not enough, the SHAPES must be the checkpoint's -- under
/// the rank policy of P4.3-e, which accepts a checkpoint shape whose extra
/// singleton axes the graph does not carry.
pub fn manifest_shape_verdicts(
    manifest: &[ManifestEntry],
    half: Half,
    shapes: &[(String, Vec<usize>)],
) -> Vec<ShapeVerdict> {
    manifest_shape_verdicts_under(manifest, half, shapes, LoadPolicy::Reference)
}

/// The same verdicts under an explicit policy (the P4.3-e evidence driver).
pub fn manifest_shape_verdicts_under(
    manifest: &[ManifestEntry],
    half: Half,
    shapes: &[(String, Vec<usize>)],
    policy: LoadPolicy,
) -> Vec<ShapeVerdict> {
    shapes
        .iter()
        .map(|(key, graph)| ShapeVerdict {
            key: key.clone(),
            graph: graph.clone(),
            manifest: manifest_shape_for(manifest, half, key),
            policy,
        })
        .collect()
}

/// The video decoder's shape verdicts for one config.
pub fn video_vae_decoder_shape_verdicts(
    manifest: &[ManifestEntry],
    cfg: &VideoVaeDecoderCfg,
) -> Result<Vec<ShapeVerdict>, String> {
    video_vae_decoder_shape_verdicts_under(manifest, cfg, LoadPolicy::Reference)
}

/// [`video_vae_decoder_shape_verdicts`] under an explicit rank policy.
pub fn video_vae_decoder_shape_verdicts_under(
    manifest: &[ManifestEntry],
    cfg: &VideoVaeDecoderCfg,
    policy: LoadPolicy,
) -> Result<Vec<ShapeVerdict>, String> {
    let shapes = video_vae_decoder_shapes(cfg)?;
    Ok(manifest_shape_verdicts_under(
        manifest,
        Half::Decoder,
        &shapes,
        policy,
    ))
}

/// Load only the keys in `want` from the real video VAE decoder file.
pub fn video_vae_decoder_subset_from_safetensors(
    manifest: &[ManifestEntry],
    cfg: &VideoVaeDecoderCfg,
    want: &[String],
    bytes: &[u8],
) -> Result<TensorBag, String> {
    video_vae_decoder_subset_from_safetensors_under(
        manifest,
        cfg,
        want,
        bytes,
        LoadPolicy::Reference,
    )
}

/// [`video_vae_decoder_subset_from_safetensors`] under an explicit rank policy.
pub fn video_vae_decoder_subset_from_safetensors_under(
    manifest: &[ManifestEntry],
    cfg: &VideoVaeDecoderCfg,
    want: &[String],
    bytes: &[u8],
    policy: LoadPolicy,
) -> Result<TensorBag, String> {
    let reference = video_vae_decoder_subset_bag(cfg, want)?;
    map_like_under(
        &reference,
        manifest,
        Half::Decoder,
        "video VAE decoder subset",
        bytes,
        policy,
    )
}

/// The local bag keys a reference bag carries, in a stable order.
pub fn bag_keys(bag: &TensorBag) -> Vec<String> {
    bag.keys().into_iter().map(str::to_string).collect()
}

/// The shapes `key` has in `bag`, or an error naming the key.
fn shape_of(bag: &TensorBag, key: &str) -> Result<Vec<usize>, String> {
    bag.get(key).map(|tensor| tensor.shape().to_vec())
}

/// Require that a loaded bag can be read as the reference bag, and reconcile the
/// checkpoint's rank convention with the graph's (P4.3-e).
///
/// This is the contract between the checkpoint and the graph: the ported modules
/// index the bag by local key and assume the shape the builder produced. A key
/// whose checkpoint shape differs only by extra singleton axes is RESHAPED to the
/// graph's shape -- same payload, same element count, and only the graph shape is
/// ever written, so no value is invented or dropped. Anything else is a real
/// disagreement and is refused BY NAME with both shapes and the reduction tried.
fn reconcile_shapes(
    reference: &TensorBag,
    loaded: &mut TensorBag,
    policy: LoadPolicy,
) -> Result<(), String> {
    let want = bag_keys(reference);
    let got = bag_keys(loaded);
    if want.len() != got.len() {
        return Err(format!(
            "checkpoint bag carries {} tensor(s) but the graph reads {}",
            got.len(),
            want.len()
        ));
    }
    for key in &want {
        let want_shape = shape_of(reference, key)?;
        let got_shape = shape_of(loaded, key).map_err(|_| {
            format!("checkpoint bag is missing the graph's key {key:?} after mapping")
        })?;
        match shape_agreement(&want_shape, &got_shape, policy) {
            ShapeAgreement::Exact => {}
            ShapeAgreement::Reduced { .. } => {
                loaded.reshape(key, &want_shape).map_err(|error| {
                    format!("checkpoint bag key {key}: singleton-axis reduction failed: {error}")
                })?;
            }
            ShapeAgreement::Disagree => {
                return Err(format!(
                    "checkpoint bag carries {key} as {got_shape:?} but the graph reads \
                     {want_shape:?} under policy {policy:?}: {}",
                    describe_reduction(&want_shape, &got_shape, policy)
                ));
            }
        }
    }
    loaded.validate()?;
    Ok(())
}

/// Map a safetensors file into a bag whose key set is `reference`'s, under an
/// explicit rank policy (the P4.3-e evidence driver drives the wrong policies
/// through this same function).
fn map_like_under(
    reference: &TensorBag,
    manifest: &[ManifestEntry],
    half: Half,
    file_name: &str,
    bytes: &[u8],
    policy: LoadPolicy,
) -> Result<TensorBag, String> {
    let file =
        StFile::parse(bytes).map_err(|error| format!("{file_name}: safetensors: {error}"))?;
    let keys = bag_keys(reference);
    let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
    let (mut bag, _report) = map_into_bag_half(manifest, half, &key_refs, &file, bytes)
        .map_err(|error| format!("{file_name}: {error}"))?;
    reconcile_shapes(reference, &mut bag, policy)
        .map_err(|error| format!("{file_name}: {error}"))?;
    Ok(bag)
}

/// The video VAE decoder bag, loaded from the real `video_vae/*.safetensors`.
pub fn video_vae_decoder_bag_from_safetensors(
    manifest: &[ManifestEntry],
    cfg: &VideoVaeDecoderCfg,
    bytes: &[u8],
) -> Result<TensorBag, String> {
    video_vae_decoder_bag_from_safetensors_under(manifest, cfg, bytes, LoadPolicy::Reference)
}

/// [`video_vae_decoder_bag_from_safetensors`] under an explicit rank policy.
pub fn video_vae_decoder_bag_from_safetensors_under(
    manifest: &[ManifestEntry],
    cfg: &VideoVaeDecoderCfg,
    bytes: &[u8],
    policy: LoadPolicy,
) -> Result<TensorBag, String> {
    let reference = video_vae_decoder_bag_for(cfg)?;
    map_like_under(
        &reference,
        manifest,
        Half::Decoder,
        "video VAE",
        bytes,
        policy,
    )
}

/// The audio VAE decoder bag, loaded from the real `audio_vae/*.safetensors`.
pub fn audio_decoder_bag_from_safetensors(
    manifest: &[ManifestEntry],
    cfg: &AudioDecoderCfg,
    bytes: &[u8],
) -> Result<TensorBag, String> {
    audio_decoder_bag_from_safetensors_under(manifest, cfg, bytes, LoadPolicy::Reference)
}

/// [`audio_decoder_bag_from_safetensors`] under an explicit rank policy.
pub fn audio_decoder_bag_from_safetensors_under(
    manifest: &[ManifestEntry],
    cfg: &AudioDecoderCfg,
    bytes: &[u8],
    policy: LoadPolicy,
) -> Result<TensorBag, String> {
    let reference = audio_decoder_bag_for(cfg)?;
    map_like_under(
        &reference,
        manifest,
        Half::Decoder,
        "audio VAE decoder",
        bytes,
        policy,
    )
}

/// The audio VAE encoder bag, loaded from the same audio safetensors file.
pub fn audio_encoder_bag_from_safetensors(
    manifest: &[ManifestEntry],
    cfg: &AudioEncoderCfg,
    bytes: &[u8],
) -> Result<TensorBag, String> {
    audio_encoder_bag_from_safetensors_under(manifest, cfg, bytes, LoadPolicy::Reference)
}

/// [`audio_encoder_bag_from_safetensors`] under an explicit rank policy.
pub fn audio_encoder_bag_from_safetensors_under(
    manifest: &[ManifestEntry],
    cfg: &AudioEncoderCfg,
    bytes: &[u8],
    policy: LoadPolicy,
) -> Result<TensorBag, String> {
    let reference = audio_encoder_bag_for(cfg)?;
    map_like_under(
        &reference,
        manifest,
        Half::Encoder,
        "audio VAE encoder",
        bytes,
        policy,
    )
}

/// The video VAE's 3D-CNN ENCODER bag, loaded from the video safetensors file.
///
/// The reference encoders read it (`ENC_FCN3D`), and the checkpoint spells these
/// tensors under the `encoder.` prefix, which is why this half is `Encoder` even
/// though the file is the video VAE's.
pub fn video_vae_encoder_bag_from_safetensors(
    manifest: &[ManifestEntry],
    bytes: &[u8],
) -> Result<TensorBag, String> {
    video_vae_encoder_bag_for_from_safetensors(manifest, &crate::vae::weights::ENCFCN, bytes)
}

/// The same bag for an arbitrary encoder config (P4.3-d: the real checkpoint's
/// `encoder.*` tensors carry the SHIPPED geometry).
pub fn video_vae_encoder_bag_for_from_safetensors(
    manifest: &[ManifestEntry],
    cfg: &crate::vae::weights::EncfcnCfg,
    bytes: &[u8],
) -> Result<TensorBag, String> {
    video_vae_encoder_bag_for_from_safetensors_under(manifest, cfg, bytes, LoadPolicy::Reference)
}

/// [`video_vae_encoder_bag_for_from_safetensors`] under an explicit rank policy.
pub fn video_vae_encoder_bag_for_from_safetensors_under(
    manifest: &[ManifestEntry],
    cfg: &crate::vae::weights::EncfcnCfg,
    bytes: &[u8],
    policy: LoadPolicy,
) -> Result<TensorBag, String> {
    let reference = crate::vae::weights::encfcn_bag_for(cfg)?;
    map_like_under(
        &reference,
        manifest,
        Half::Encoder,
        "video VAE encoder",
        bytes,
        policy,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae::manifest::{AUDIO_VAE_MANIFEST, VIDEO_VAE_MANIFEST};
    use crate::vae::weights::{
        AUDIO_DECODER, AUDIO_ENCODER, AUDIO_ENCODER_SHIPPED, VIDEO_VAE_DECODER,
    };

    /// Every bag key the graph reads for the two DECODERS and the video VAE's CNN
    /// ENCODER is spelled by the REAL manifest, and the SHIPPED audio-encoder
    /// geometry is too. The reduced audio encoder is the documented exception:
    /// its 5-rate-to-2-rate tail has no counterpart in the checkpoint, and those
    /// three keys are named here rather than silently allowed.
    /// The three shipped shapes the rank policy exists for, plus the grouped
    /// convolution it must NOT touch (P4.3-e).
    #[test]
    fn exact_match_first_keeps_a_grouped_convolution_intact() {
        // `decoder.register_tokens`: the checkpoint keeps a leading 1.
        assert_eq!(
            shape_agreement(&[4, 2048], &[1, 4, 2048], LoadPolicy::Reference),
            ShapeAgreement::Reduced { dropped: vec![0] }
        );
        // The audio encoder's Snake alpha: a leading AND a trailing 1.
        assert_eq!(
            shape_agreement(&[64], &[1, 64, 1], LoadPolicy::Reference),
            ShapeAgreement::Reduced {
                dropped: vec![0, 2]
            }
        );
        // `mean_proj.weight`: only a trailing 1.
        assert_eq!(
            shape_agreement(&[32, 32], &[32, 32, 1], LoadPolicy::Reference),
            ShapeAgreement::Reduced { dropped: vec![2] }
        );
        // `conv_post.weight` is a grouped convolution whose graph shape KEEPS its
        // leading 1: exact match comes first, so the policy must leave it alone.
        assert_eq!(
            shape_agreement(&[1, 8, 7], &[1, 8, 7], LoadPolicy::Reference),
            ShapeAgreement::Exact
        );
        // A WIDTH difference is NOT a rank difference, whatever the widths: the
        // rank policy must refuse it rather than squeeze it into agreement. The
        // 24-vs-48 pair is the concrete case P4.3-f fixed on the GRAPH side
        // (`VIDEO_VAE_ENCODER_SHIPPED.z_channels` now carries the checkpoint's 48
        // moments width), and the `encoder-z-4` mutation restores exactly this pair.
        assert_eq!(
            shape_agreement(&[24], &[48], LoadPolicy::Reference),
            ShapeAgreement::Disagree
        );
        assert_eq!(
            shape_agreement(
                &[24, 1024, 3, 3, 3],
                &[48, 1024, 3, 3, 3],
                LoadPolicy::Reference
            ),
            ShapeAgreement::Disagree
        );
    }

    /// Each wrong policy fails on a DIFFERENT clause, which is what makes the
    /// reference policy load-bearing rather than incidental.
    #[test]
    fn every_wrong_policy_fails_on_its_own_clause() {
        // Never squeeze: the outer axes are refused.
        assert_eq!(
            shape_agreement(&[4, 2048], &[1, 4, 2048], LoadPolicy::NeverSqueeze),
            ShapeAgreement::Disagree
        );
        // Always squeeze: the exact grouped convolution is destroyed.
        assert_eq!(
            shape_agreement(&[1, 8, 7], &[1, 8, 7], LoadPolicy::AlwaysSqueeze),
            ShapeAgreement::Disagree
        );
        // Strip leading only: a trailing singleton is out of reach.
        assert_eq!(
            shape_agreement(&[64], &[1, 64, 1], LoadPolicy::StripLeadingOnly),
            ShapeAgreement::Disagree
        );
        assert_eq!(
            shape_agreement(&[4, 2048], &[1, 4, 2048], LoadPolicy::StripLeadingOnly),
            ShapeAgreement::Reduced { dropped: vec![0] }
        );
        // Preferring the last valid subset is verdict-neutral on the shipped
        // shapes: each of them has exactly one valid subset.
        for (graph, checkpoint) in [
            (vec![4, 2048], vec![1, 4, 2048]),
            (vec![64], vec![1, 64, 1]),
            (vec![32, 32], vec![32, 32, 1]),
        ] {
            assert_eq!(
                shape_agreement(&graph, &checkpoint, LoadPolicy::LastSubset),
                shape_agreement(&graph, &checkpoint, LoadPolicy::Reference)
            );
        }
    }

    /// Reshaping to the graph's shape keeps the payload and refuses a wrong
    /// element count, so the reduction can never invent or drop a value.
    #[test]
    fn reshape_keeps_the_payload_and_checks_the_element_count() {
        let mut bag = TensorBag::new();
        bag.insert("t", &[1, 4, 2048], vec![0.5f32; 8192])
            .expect("insert");
        bag.reshape("t", &[4, 2048]).expect("reshape");
        assert_eq!(bag.get("t").expect("get").shape(), &[4, 2048]);
        assert_eq!(bag.get("t").expect("get").data().len(), 8192);
        assert!(bag.reshape("t", &[4, 2047]).is_err());
        assert!(bag.reshape("missing", &[1]).is_err());
    }

    #[test]
    fn every_shipped_decoder_key_resolves_in_the_real_manifest() {
        let reference = video_vae_decoder_bag_for(&VIDEO_VAE_DECODER).expect("video reference");
        for key in bag_keys(&reference) {
            crate::vae::mapper::resolve(VIDEO_VAE_MANIFEST, &key)
                .unwrap_or_else(|error| panic!("video key {key:?}: {error}"));
        }
        let encoder = crate::vae::weights::encfcn_bag().expect("video encoder reference");
        for key in bag_keys(&encoder) {
            crate::vae::mapper::resolve_half(VIDEO_VAE_MANIFEST, Half::Encoder, &key)
                .unwrap_or_else(|error| panic!("video encoder key {key:?}: {error}"));
        }
        let decoder = audio_decoder_bag_for(&AUDIO_DECODER).expect("audio decoder reference");
        for key in bag_keys(&decoder) {
            crate::vae::mapper::resolve(AUDIO_VAE_MANIFEST, &key)
                .unwrap_or_else(|error| panic!("audio decoder key {key:?}: {error}"));
        }
        let shipped = audio_encoder_bag_for(&AUDIO_ENCODER_SHIPPED).expect("shipped encoder");
        for key in bag_keys(&shipped) {
            crate::vae::mapper::resolve_half(AUDIO_VAE_MANIFEST, Half::Encoder, &key)
                .unwrap_or_else(|error| panic!("shipped encoder key {key:?}: {error}"));
        }
        // The REDUCED encoder's tail is exactly the three keys the checkpoint does
        // not carry; if that ever changes, this assertion is the alarm.
        let reduced = audio_encoder_bag_for(&AUDIO_ENCODER).expect("reduced encoder");
        let missing: Vec<String> = bag_keys(&reduced)
            .into_iter()
            .filter(|key| {
                crate::vae::mapper::resolve_half(AUDIO_VAE_MANIFEST, Half::Encoder, key).is_err()
            })
            .collect();
        assert_eq!(
            missing,
            vec!["block.3.alpha", "block.4.bias", "block.4.weight"]
        );
    }

    /// The other file's manifest must NOT satisfy these keys.
    #[test]
    fn a_key_from_the_other_file_is_refused_by_name() {
        let error = crate::vae::mapper::resolve(VIDEO_VAE_MANIFEST, "conv_pre.weight")
            .expect_err("audio-only key");
        assert!(error.contains("conv_pre.weight"), "{error}");
    }

    /// A file that does not carry a needed tensor is refused by name.
    #[test]
    fn a_file_missing_a_key_is_refused_by_name() {
        let reference = video_vae_decoder_bag_for(&VIDEO_VAE_DECODER).expect("reference");
        let key = bag_keys(&reference)[0].clone();
        let name = match crate::vae::mapper::resolve(VIDEO_VAE_MANIFEST, &key).expect("resolve") {
            crate::vae::mapper::Resolved::Direct { name } => name,
            crate::vae::mapper::Resolved::WeightNorm { out, .. } => out,
        };
        // An empty (but valid) safetensors file carries nothing.
        let empty = empty_safetensors();
        let file = StFile::parse(&empty).expect("parse empty");
        assert!(file.tensor(&name).is_none());
        let error =
            video_vae_decoder_bag_from_safetensors(VIDEO_VAE_MANIFEST, &VIDEO_VAE_DECODER, &empty)
                .expect_err("missing tensor");
        assert!(error.contains(&name), "{error}");
    }

    fn empty_safetensors() -> Vec<u8> {
        let header = "{}";
        let mut out = Vec::new();
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out
    }
}
