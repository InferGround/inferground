//! P4.2-a3: map the REAL checkpoint's names onto the ported graph's bag keys.
//!
//! [`crate::vae::loader`] answers "is this file the checkpoint that ships?".
//! This module answers the next question: "which tensor does each graph position
//! read, and what has to be folded on the way in?".
//!
//! # The naming rule, verified rather than assumed
//!
//! The real file spells the video decoder's tensors with a `decoder.` prefix
//! (`minimax_h3.h:800-812` records that the loader strips it, and the vendored
//! manifest shows it on every entry), so a bag key `L` comes from
//! `decoder.<L>`. Conv weights in the audio (DAC) file are weight-normalised and
//! therefore stored as `decoder.<M>.weight_g` + `decoder.<M>.weight_v`, i.e. the
//! same rule with the ggml suffix pair instead of `.weight`. [`resolve`] probes
//! the manifest for exactly those two shapes and returns which one applies --
//! it never guesses, and an unknown key is an error.
//!
//! # What a caller gets
//!
//! [`map_into_bag`] produces a [`TensorBag`] keyed by the LOCAL names the ported
//! modules already consume (`x_embedder.weight`, `register_tokens`,
//! `conv_pre.weight`, ...), with every weight-norm pair folded through
//! [`crate::vae::vocoder::materialize_weight_norm`]. The bag validates itself on
//! insert, so a name/shape/payload disagreement cannot pass quietly.

use crate::parallel;
use crate::safetensors::StFile;
use crate::vae::loader::{apply_weight_norm_fold, lookup, FoldSpec};
use crate::vae::manifest::ManifestEntry;
use crate::vae::tensors::TensorBag;

/// How one local bag key is spelled in the checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Resolved {
    /// The checkpoint carries the tensor directly under `decoder.<local>`.
    Direct {
        /// The checkpoint name.
        name: String,
    },
    /// The checkpoint carries a weight-norm pair that must be folded.
    WeightNorm {
        /// `<name>_g`.
        g: String,
        /// `<name>_v`.
        v: String,
        /// The materialised name (`decoder.<local>`).
        out: String,
        /// The dim0 size the fold reduces over.
        dim0: usize,
    },
}

/// Which half of a checkpoint file a bag comes from.
///
/// The prefix is a property of the BAG, not something to guess: the video VAE
/// file carries both a `decoder.` transformer and an `encoder.` CNN, so the very
/// same local key (`norm_out.bias`) exists twice there and a prefix-probing
/// resolver would have to refuse it as ambiguous. The caller therefore states
/// which half it is loading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Half {
    /// `decoder.` then bare -- the video and audio VAE DECODERS. `post_quant_conv.*`
    /// sits outside the decoder and keeps its own name (`minimax_h3.h:800-812`).
    Decoder,
    /// `encoder.` then bare -- the audio VAE's DAC encoder, whose blocks are
    /// `encoder.block.<i>...` (`vae/weights.rs::audio_encoder_bag_key` strips
    /// exactly that prefix) while `pre_block.*` and `mean_proj.*` are bare.
    Encoder,
}

impl Half {
    /// The checkpoint prefixes to probe, in order.
    pub fn prefixes(self) -> &'static [&'static str] {
        match self {
            Half::Decoder => &["decoder.", ""],
            Half::Encoder => &["encoder.", ""],
        }
    }
}

/// Resolve a local bag key against a manifest, for one half of the file.
pub fn resolve_half(
    manifest: &[ManifestEntry],
    half: Half,
    local: &str,
) -> Result<Resolved, String> {
    let prefixes = half.prefixes();
    for prefix in prefixes {
        let direct = format!("{prefix}{local}");
        if lookup(manifest, direct.as_str()).is_some() {
            return Ok(Resolved::Direct { name: direct });
        }
        if let Some(base) = local.strip_suffix(".weight") {
            let g = format!("{prefix}{base}.weight_g");
            let v = format!("{prefix}{base}.weight_v");
            if let (Some(g_entry), Some(v_entry)) = (lookup(manifest, &g), lookup(manifest, &v)) {
                let dim0 = v_entry.shape.first().copied().unwrap_or(0);
                let g_dim0 = g_entry.shape.first().copied().unwrap_or(0);
                if g_dim0 != dim0 {
                    return Err(format!(
                        "weight-norm: {g} has dim0 {g_dim0} but {v} has {dim0}"
                    ));
                }
                return Ok(Resolved::WeightNorm {
                    g,
                    v,
                    out: direct,
                    dim0,
                });
            }
        }
    }
    Err(format!(
        "map: the checkpoint carries no tensor for the local key {local:?} \
         (looked for it under {prefixes:?} and for its weight-norm pair)"
    ))
}

/// Resolve a local bag key for the DECODER half (the historical entry point).
///
/// `local` is what `models/mxh3/b200x8/model/src/vae/weights.rs` calls the tensor
/// (`x_embedder.weight`, `norm_out.bias`, `conv_pre.weight`, ...).
pub fn resolve(manifest: &[ManifestEntry], local: &str) -> Result<Resolved, String> {
    resolve_half(manifest, Half::Decoder, local)
}

/// One mapped key, as recorded in the report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedKey {
    /// The local bag key.
    pub local: String,
    /// The checkpoint name (or the folded pair's `out`).
    pub checkpoint: String,
    /// Whether a weight-norm fold was applied.
    pub folded: bool,
}

/// Read the named local keys out of `file` and return them as a [`TensorBag`].
pub fn map_into_bag(
    manifest: &[ManifestEntry],
    locals: &[&str],
    file: &StFile,
    buf: &[u8],
) -> Result<(TensorBag, Vec<MappedKey>), String> {
    map_into_bag_half(manifest, Half::Decoder, locals, file, buf)
}

/// [`map_into_bag`] for a chosen half of the checkpoint file.
pub fn map_into_bag_half(
    manifest: &[ManifestEntry],
    half: Half,
    locals: &[&str],
    file: &StFile,
    buf: &[u8],
) -> Result<(TensorBag, Vec<MappedKey>), String> {
    // Each local key is read (and, for a weight-norm pair, folded) from its OWN
    // checkpoint entries; nothing here reads another key's result or reduces
    // across keys. Materialising the keys on separate cores and inserting them
    // into the bag in the caller's own order therefore reproduces the serial bag
    // byte for byte -- the same argument as `encoder::st_weights` and
    // `dit::st_weights`. The VAE halves are ~70 GB of the checkpoint's f32
    // footprint, so they matter to the load's wall time.
    let mapped = parallel::map_indexed(locals.len(), |index| {
        let local = &locals[index];
        let resolved = resolve_half(manifest, half, local)?;
        match resolved {
            Resolved::Direct { name } => {
                let entry = lookup(manifest, name.as_str())
                    .ok_or_else(|| format!("map: {name} vanished from the manifest"))?;
                if file.tensor(name.as_str()).is_none() {
                    return Err(format!(
                        "map: the file does not carry {name} (needed for {local:?})"
                    ));
                }
                let tensor = file
                    .tensor(name.as_str())
                    .ok_or_else(|| format!("map: {name} vanished from the file"))?;
                if tensor.shape != entry.shape {
                    return Err(format!(
                        "map: {name} is {:?} in the file but {:?} in the manifest",
                        tensor.shape, entry.shape
                    ));
                }
                let data = file.read_f32(buf, name.as_str())?;
                Ok((
                    (*local).to_string(),
                    entry.shape.to_vec(),
                    data,
                    MappedKey {
                        local: (*local).to_string(),
                        checkpoint: name,
                        folded: false,
                    },
                ))
            }
            Resolved::WeightNorm { g, v, out, dim0 } => {
                let spec = FoldSpec {
                    g: g.clone(),
                    v: v.clone(),
                    out: out.clone(),
                    dim0,
                };
                let folded = apply_weight_norm_fold(file, buf, &spec)?;
                let v_entry = lookup(manifest, &v)
                    .ok_or_else(|| format!("map: {v} vanished from the manifest"))?;
                Ok((
                    (*local).to_string(),
                    v_entry.shape.to_vec(),
                    folded,
                    MappedKey {
                        local: (*local).to_string(),
                        checkpoint: out,
                        folded: true,
                    },
                ))
            }
        }
    })
    .into_iter()
    .collect::<Result<Vec<_>, String>>()?;
    let mut bag = TensorBag::new();
    let mut report = Vec::with_capacity(mapped.len());
    for (local, shape, data, key) in mapped {
        bag.insert(&local, &shape, data)?;
        report.push(key);
    }
    bag.validate()?;
    Ok((bag, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vae::manifest::{AUDIO_VAE_MANIFEST, VIDEO_VAE_MANIFEST};

    #[test]
    fn direct_and_weight_norm_keys_resolve_against_the_real_manifests() {
        assert_eq!(
            resolve(VIDEO_VAE_MANIFEST, "x_embedder.weight").expect("direct"),
            Resolved::Direct {
                name: "decoder.x_embedder.weight".to_string()
            }
        );
        assert_eq!(
            resolve(VIDEO_VAE_MANIFEST, "register_tokens").expect("direct"),
            Resolved::Direct {
                name: "decoder.register_tokens".to_string()
            }
        );
        // The audio file's convs are weight-normalised.
        match resolve(AUDIO_VAE_MANIFEST, "conv_pre.weight").expect("fold") {
            Resolved::WeightNorm { g, v, out, dim0 } => {
                assert_eq!(g, "decoder.conv_pre.weight_g");
                assert_eq!(v, "decoder.conv_pre.weight_v");
                assert_eq!(out, "decoder.conv_pre.weight");
                assert_eq!(dim0, 1024);
            }
            other => panic!("expected a weight-norm resolution, got {other:?}"),
        }
        // `post_quant_conv.*` sits OUTSIDE the decoder and keeps its own name.
        assert_eq!(
            resolve(VIDEO_VAE_MANIFEST, "post_quant_conv.weight").expect("direct"),
            Resolved::Direct {
                name: "post_quant_conv.weight".to_string()
            }
        );
        // The alpha/beta scalars are plain tensors in the audio file.
        assert_eq!(
            resolve(AUDIO_VAE_MANIFEST, "activation_post.act.alpha").expect("direct"),
            Resolved::Direct {
                name: "decoder.activation_post.act.alpha".to_string()
            }
        );
        // The real audio file carries NO `conv_post.bias` (bias-less final conv).
        assert!(resolve(AUDIO_VAE_MANIFEST, "conv_post.bias").is_err());
    }

    #[test]
    fn an_unknown_key_is_an_error_naming_the_key() {
        let error = resolve(VIDEO_VAE_MANIFEST, "not.a.tensor").unwrap_err();
        assert!(error.contains("not.a.tensor"), "{error}");
        // A name that exists only in the OTHER file must not resolve here.
        assert!(resolve(VIDEO_VAE_MANIFEST, "conv_pre.weight").is_err());
    }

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

    #[test]
    fn maps_a_direct_tensor_and_a_folded_pair_into_the_bag() {
        // post_quant_conv.weight is [24, 24, 1, 1, 1] = 576 f32, and the
        // conv_post pair is g [1, 1, 1] + v [1, 8, 7].
        let buf = build(&[
            ("post_quant_conv.weight", "F32", &[24, 24, 1, 1, 1], 2304),
            ("decoder.conv_post.weight_g", "F32", &[1, 1, 1], 4),
            ("decoder.conv_post.weight_v", "F32", &[1, 8, 7], 224),
        ]);
        let file = StFile::parse(&buf).expect("parse");
        let (bag, report) = map_into_bag(
            // post_quant_conv is a video tensor, conv_post an audio one: map each
            // against its own manifest, so do two passes here.
            VIDEO_VAE_MANIFEST,
            &["post_quant_conv.weight"],
            &file,
            &buf,
        )
        .expect("video map");
        assert_eq!(bag.len(), 1);
        assert_eq!(bag.get("post_quant_conv.weight").unwrap().len(), 576);
        assert_eq!(report[0].checkpoint, "post_quant_conv.weight");
        assert!(!report[0].folded);

        let (bag, report) = map_into_bag(AUDIO_VAE_MANIFEST, &["conv_post.weight"], &file, &buf)
            .expect("audio map");
        assert_eq!(bag.len(), 1);
        assert_eq!(bag.get("conv_post.weight").unwrap().shape(), &[1, 8, 7]);
        assert!(report[0].folded);
        assert_eq!(report[0].checkpoint, "decoder.conv_post.weight");
    }

    #[test]
    fn a_file_missing_a_mapped_tensor_is_an_error_naming_it() {
        let buf = build(&[("post_quant_conv.weight", "F32", &[2], 8)]);
        let file = StFile::parse(&buf).expect("parse");
        let error =
            map_into_bag(VIDEO_VAE_MANIFEST, &["x_embedder.weight"], &file, &buf).unwrap_err();
        assert!(error.contains("decoder.x_embedder.weight"), "{error}");
    }

    #[test]
    fn a_shape_disagreement_between_file_and_manifest_is_an_error() {
        // Declared [24,24,1,1,1] in the manifest, but the file says [4].
        let buf = build(&[("post_quant_conv.weight", "F32", &[4], 16)]);
        let file = StFile::parse(&buf).expect("parse");
        let error =
            map_into_bag(VIDEO_VAE_MANIFEST, &["post_quant_conv.weight"], &file, &buf).unwrap_err();
        assert!(error.contains("in the file but"), "{error}");
    }
}
