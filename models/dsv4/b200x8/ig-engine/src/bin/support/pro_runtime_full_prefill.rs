//! Manifest for fixed SGLang SM100a prefill on a 32-slot owner.
use super::{arg, PackedArtifact, WoaFp8Assets, R};
use ig_engine::{
    ProFullAttentionArtifacts, ProFullPrefillArtifacts, ProMegaMoeArtifact, ProMhcM8192Artifacts,
    ProPackedC4FullPrefillArtifacts, ProPackedQLora8192Artifacts, ProWoaFp8Artifacts,
};
use serde::Deserialize;
use std::{io::Read, path::Path};

pub(super) const PREFILL: usize = 8192;
pub(super) const CAPACITY: usize = 8320;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Manifest {
    schema: u32,
    flash: PackedArtifact,
    query: PackedArtifact,
    inverse_rope: PackedArtifact,
    q_lora: QLora,
    compressor: PackedArtifact,
    c4_writer: PackedArtifact,
    c4: C4,
    c128_writer: PackedArtifact,
    woa: WoaFp8Assets,
    mhc: Mhc,
    score: PackedArtifact,
    /// Varlen prefill (`[scheduler] varlen_prefill`): the row buckets' mHC plans.
    /// Optional; the official path never reads it.
    #[serde(default)]
    varlen_mhc: Option<VarlenMhc>,
    /// Item B4 (`IG_PRO_C4_DEVICE_PLAN`): SGLang's sparse prefill index combine for the
    /// varlen C4 layers (the Triton launch library and one cubin per SEARCH_STEPS).
    /// Optional; the official path never reads it.
    #[serde(default)]
    varlen_c4_combine: Option<VarlenC4Combine>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VarlenC4Combine {
    launcher: PackedArtifact,
    kernels: Vec<VarlenC4CombineKernel>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VarlenC4CombineKernel {
    search_steps: u32,
    cubin: PackedArtifact,
}

/// The varlen buckets' mHC plans: the row-bucket bridge, and per bucket its
/// SGLang split-K prenorm cubin and fused pre + norm TileLang module. The TVM
/// runtime and the row-independent post module are the official plan's.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VarlenMhc {
    bridge: PackedArtifact,
    buckets: Vec<VarlenMhcBucket>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VarlenMhcBucket {
    rows: usize,
    pre: PackedArtifact,
    deepgemm_cubin: PackedArtifact,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QLora {
    /// The Q-LoRA RMSNorm cubin, launched in-repo (pro_q_lora_norm.rs).
    cubin: PackedArtifact,
    // The CuTe DSL module, its bridge and runtimes of earlier templates: accepted, not loaded.
    #[serde(default, rename = "bridge")]
    _bridge: Option<PackedArtifact>,
    #[serde(default, rename = "tvm")]
    _tvm: Option<PackedArtifact>,
    #[serde(default, rename = "cute")]
    _cute: Option<PackedArtifact>,
    #[serde(default, rename = "kernel")]
    _kernel: Option<PackedArtifact>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct C4 {
    query: PackedArtifact,
    nonpaged: PackedArtifact,
    gather: PackedArtifact,
    gather_kernel: String,
    gather_shared_bytes: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mhc {
    bridge: PackedArtifact,
    tvm_runtime: PackedArtifact,
    post: PackedArtifact,
    pre: PackedArtifact,
    deepgemm_cubin: PackedArtifact,
}

pub(super) fn load(args: &[String]) -> R<Option<Manifest>> {
    const FLAG: &str = "--packed-full-prefill-artifacts";
    let count = args.iter().filter(|arg| *arg == FLAG).count();
    if count == 0 {
        return Ok(None);
    }
    let path = Path::new(arg(args, FLAG)?);
    if count != 1 || !path.is_absolute() {
        return Err("Full prefill requires one absolute manifest path".into());
    }
    let file = std::fs::File::open(path)?;
    const MAX: u64 = 64 * 1024;
    if !file.metadata()?.is_file() {
        return Err("Full prefill manifest must be a regular file".into());
    }
    let mut bytes = Vec::new();
    file.take(MAX + 1).read_to_end(&mut bytes)?;
    if bytes.len() > MAX as usize {
        return Err("Full prefill manifest exceeds 64 KiB".into());
    }
    let assets: Manifest = serde_json::from_slice(&bytes)?;
    assets.borrow()?;
    Ok(Some(assets))
}

impl Manifest {
    /// Varlen prefill: each bucket's (rows, mHC plan artifacts), if the manifest has them.
    pub(super) fn varlen_mhc(&self) -> R<Option<Vec<(usize, ProMhcM8192Artifacts<'_>)>>> {
        let Some(varlen) = &self.varlen_mhc else { return Ok(None) };
        varlen.buckets.iter().map(|bucket| Ok((bucket.rows, ProMhcM8192Artifacts {
            bridge: varlen.bridge.borrow()?,
            tvm_runtime: self.mhc.tvm_runtime.borrow()?,
            post: self.mhc.post.borrow()?,
            pre: bucket.pre.borrow()?,
            deepgemm_cubin: bucket.deepgemm_cubin.borrow()?,
        }))).collect::<R<Vec<_>>>().map(Some)
    }

    /// Item B4: the C4 combine artifacts, if the manifest has them.
    pub(super) fn varlen_c4_combine(&self) -> R<Option<ig_engine::ProC4CombineArtifacts<'_>>> {
        let Some(combine) = &self.varlen_c4_combine else { return Ok(None) };
        Ok(Some(ig_engine::ProC4CombineArtifacts {
            launcher: combine.launcher.borrow()?,
            kernels: combine.kernels.iter()
                .map(|kernel| Ok((kernel.search_steps, kernel.cubin.borrow()?)))
                .collect::<R<Vec<_>>>()?,
        }))
    }

    pub(super) fn borrow(&self) -> R<ProFullPrefillArtifacts<'_>> {
        if self.schema != 1 || self.woa.schema != 1 {
            return Err("Full prefill artifact schema differs".into());
        }
        let score = self.score.borrow()?;
        Ok(ProFullPrefillArtifacts {
            attention: ProFullAttentionArtifacts {
                flash: self.flash.borrow()?,
                query: self.query.borrow()?,
                inverse_rope: self.inverse_rope.borrow()?,
                q_lora: ProPackedQLora8192Artifacts { cubin: self.q_lora.cubin.borrow()? },
                compressor: self.compressor.borrow()?,
                c4_writer: self.c4_writer.borrow()?,
                c4_selector: ProPackedC4FullPrefillArtifacts {
                    query: self.c4.query.borrow()?,
                    nonpaged: self.c4.nonpaged.borrow()?,
                    gather: self.c4.gather.borrow()?,
                    gather_kernel: &self.c4.gather_kernel,
                    gather_shared_bytes: self.c4.gather_shared_bytes,
                },
                c128_writer: self.c128_writer.borrow()?,
                woa: ProWoaFp8Artifacts {
                    quant: self.woa.quant.borrow()?,
                    launch: self.woa.launch.borrow()?,
                    cubin: self.woa.cubin.borrow()?,
                },
            },
            mhc: ProMhcM8192Artifacts {
                bridge: self.mhc.bridge.borrow()?,
                tvm_runtime: self.mhc.tvm_runtime.borrow()?,
                post: self.mhc.post.borrow()?,
                pre: self.mhc.pre.borrow()?,
                deepgemm_cubin: self.mhc.deepgemm_cubin.borrow()?,
            },
            score_topk: ProMegaMoeArtifact {
                path: score.path,
                sha256: score.sha256,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shipped launch spec's full-prefill manifest, as the workers read it: the M8192
    /// Q-LoRA RMSNorm launches the cute-norm cubin (the one the B32 graphs launch); an
    /// earlier template's CuTe DSL module, bridge and runtimes are accepted and not loaded,
    /// and without the cubin the block does not parse.
    #[test]
    fn the_m8192_q_lora_reads_the_cute_norm_cubin() {
        let spec: serde_json::Value =
            serde_json::from_str(include_str!("../../../../dsv4pro-serve/launch/r3u.json")).unwrap();
        let text = spec["files"]["full-prefill-assets.json"].to_string().replace("{kernels}", "/k");
        let manifest: Manifest = serde_json::from_str(&text).unwrap();
        assert_eq!(manifest.q_lora.cubin.path, Path::new("/k/dsv4pro/cute-norm/q_lora_rmsnorm.cubin"));
        assert_eq!(manifest.q_lora.cubin.sha256, ig_engine::PRO_Q_LORA_CUBIN_SHA256);
        let mut old: serde_json::Value = serde_json::from_str(&text).unwrap();
        let cubin = old["q_lora"]["cubin"].clone();
        for key in ["bridge", "tvm", "cute", "kernel"] {
            old["q_lora"][key] = cubin.clone();
        }
        assert!(serde_json::from_value::<Manifest>(old.clone()).is_ok());
        old["q_lora"].as_object_mut().unwrap().remove("cubin");
        assert!(serde_json::from_value::<Manifest>(old).is_err());
    }
}
