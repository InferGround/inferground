//! Model-owned host binding for the original DeepInfer BF16 vocabulary head.

use super::{ffi, head_f32_enabled, last_error, Buffer, Geo};
use crate::cudamem;
use ds41f_sys::abi::status;
use serde_json::{json, Value};
use std::{ffi::c_void, path::Path, ptr::NonNull, sync::OnceLock};

const HIDDEN: usize = 5120;
const VOCAB: usize = 129280;

struct Artifact {
    env: &'static str,
    rows: &'static [usize],
    cubin_sha256: &'static str,
    bytes: usize,
    source_sha256: &'static str,
    cache_key: &'static str,
}

const ARTIFACTS: [Artifact; 5] = [
    Artifact {
        env: "DS41F_R10_NATIVE_HEAD_SMALL_DIR",
        // A packed tail dispatch samples one row per completed prompt (up to 8). The
        // instance's M is a runtime argument and each row's product is independent of M.
        rows: &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        cubin_sha256: "8972acd557c13bc3069f17b14c81d9eb336ec43a89a5986354f9a8599cba747e",
        bytes: 42456,
        source_sha256: "31019542fd0824a44a4bdd0f2d7d4bf0dfea91c78a1d8cb3cb34bfbd5441d12f",
        cache_key: "49da89cded24b95cc5408465102a01e2",
    },
    Artifact {
        env: "DS41F_R10_NATIVE_HEAD_WIDE_DIR",
        // 17..=32 rows (the 20-row draft bucket among them) on the same instance.
        rows: &[24, 32, 17, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31],
        cubin_sha256: "9fe2a1716295a83f316d18b07e52811508fe6aa02c181f06979b6df262d3ebef",
        bytes: 43560,
        source_sha256: "dec47230e42290b3b0f777ccd04208473dc11aacf703760436f987fbd290efe2",
        cache_key: "67ce895a0b9a1ad4056cced68e4d4c13",
    },
    Artifact {
        env: "DS41F_R10_NATIVE_HEAD_FULL_DIR",
        rows: &[256, 512, 1024],
        cubin_sha256: "57b311408de86292c43103b6ba2f919cf8b1b5c75d9571bdeb82d680565f4678",
        bytes: 48032,
        source_sha256: "ae969ae06231f6d13a0514012011c35bec5c92848002ba6c33aa2c8480d9e077",
        cache_key: "6b85a79650115a6d1736b26cdd403a54",
    },
    // DeepInfer's own BLOCK_M 192 instance (192-row verify head), harvested from its
    // DeepGEMM JIT cache (the DS41F_R11_NATIVE_HEAD_192_DIR asset).
    Artifact {
        env: "DS41F_R11_NATIVE_HEAD_192_DIR",
        // The 48/96/144-row verify buckets replay the same instance (M is a runtime
        // argument; each row's product is independent of M).
        rows: &[48, 96, 144, 192],
        cubin_sha256: "9484a1705e8973ca2d6ea0d8d516c597a24c8ab1107ae9e8f9a49f31412197ab",
        bytes: 43024,
        source_sha256: "4aef56f3205f068083ba93d654ef90526d413f84f1f8e9e84697adbb7062499e",
        cache_key: "e8d403dd4d99b2ebdfb89066d2bdc920",
    },
    // DeepInfer's BLOCK_M 160 instance (the 32 x 5 DSpark draft head),
    // harvested from its DeepGEMM JIT cache (the DS41F_R11_NATIVE_HEAD_160_DIR asset).
    Artifact {
        env: "DS41F_R11_NATIVE_HEAD_160_DIR",
        // The 40/80/120-row draft buckets on the same instance.
        rows: &[160, 40, 80, 120],
        cubin_sha256: "71cca7a290955e2c82b4acdec0b89a8fea63ed150bb1ea6d9496a49220a7fa54",
        bytes: 50216,
        source_sha256: "f61fb2f1ed39252da30db4073236dacc5dc7fcf11efc5b87af44e6ce05f139f7",
        cache_key: "33634cf2edbee2b939b9b6dffe5d07c0",
    },
];

struct LoadedArtifact {
    owner: NonNull<c_void>,
    spec: &'static Artifact,
    host_enqueues: u64,
    capture_enqueues: u64,
}

impl LoadedArtifact {
    fn load(spec: &'static Artifact, path: &Path) -> Result<Self, String> {
        let cubin = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        if cubin.len() != spec.bytes || crate::tapio::sha256_hex(&cubin) != spec.cubin_sha256 {
            return Err(format!(
                "{} does not contain the pinned DeepInfer head cubin",
                spec.env
            ));
        }
        let mut raw = std::ptr::null_mut();
        // SAFETY: CUDA loads the verified image synchronously, and raw is writable.
        let code = unsafe {
            ffi::d41f_native_head_load(cubin.as_ptr().cast(), spec.rows[0] as i32, &mut raw)
        };
        if code != status::OK {
            return Err(format!("{}: {}", spec.env, last_error()));
        }
        let owner = NonNull::new(raw).ok_or("Pinned DeepInfer head did not return a CUDA owner")?;
        Ok(Self {
            owner,
            spec,
            host_enqueues: 0,
            capture_enqueues: 0,
        })
    }

    fn launch(&mut self, input: &Buffer, weight: &Buffer, out: &Buffer) -> Result<(), String> {
        if !input.is_device() || !weight.is_device() || !out.is_device() {
            return Err("Pinned DeepInfer head requires device buffers".into());
        }
        let entry = "d41f_native_head_launch";
        let stream = ds41f_shim::stream::entry(entry)?;
        if stream.is_null() || stream != cudamem::copy_stream() {
            return Err("Pinned DeepInfer head requires the model stream".into());
        }
        // SAFETY: the model retains the CUDA owner and each descriptor's live storage.
        let code = unsafe {
            ffi::d41f_native_head_launch(
                self.owner.as_ptr(),
                input.ptr(),
                weight.ptr(),
                out.out_ptr(),
                stream,
            )
        };
        if code != status::OK {
            return Err(format!("{entry}: {}", last_error()));
        }
        self.host_enqueues += 1;
        self.capture_enqueues += u64::from(cudamem::capture_active());
        Ok(())
    }

    fn report(&self) -> Value {
        json!({
            "rows": self.spec.rows,
            "cubin_sha256": self.spec.cubin_sha256,
            "source_sha256": self.spec.source_sha256,
            "cache_key": self.spec.cache_key,
            "pdl": true,
            "host_enqueues": self.host_enqueues,
            "capture_enqueues": self.capture_enqueues,
        })
    }
}

impl Drop for LoadedArtifact {
    fn drop(&mut self) {
        // SAFETY: this is the unique Rust owner of the C++ handle.
        unsafe { ffi::d41f_native_head_destroy(self.owner.as_ptr()) };
    }
}

pub(super) struct NativeHead {
    kernels: Vec<LoadedArtifact>,
}

/// One pinned DeepInfer sm100_bf16_gemm instance outside the vocabulary
/// head's admission table (the markov GEMM, K = 256 with C accumulation), launched through
/// the strided head entry on the model stream.
pub(crate) struct PinnedHeadGemm {
    owner: NonNull<c_void>,
    rows: usize,
}

impl PinnedHeadGemm {
    pub(crate) fn load(env: &str, cubin_sha256: &str, bytes: usize, rows: usize) -> Result<Self, String> {
        let directory = std::env::var_os(env).ok_or_else(|| format!("Missing {env}"))?;
        let path = Path::new(&directory).join("kernel.cubin");
        let cubin = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        if cubin.len() != bytes || crate::tapio::sha256_hex(&cubin) != cubin_sha256 {
            return Err(format!("{env} does not contain the pinned DeepInfer GEMM cubin"));
        }
        let mut raw = std::ptr::null_mut();
        // SAFETY: CUDA loads the verified image synchronously, and raw is writable.
        let code = unsafe { ffi::d41f_native_head_load(cubin.as_ptr().cast(), rows as i32, &mut raw) };
        if code != status::OK {
            return Err(format!("{env}: {}", last_error()));
        }
        let owner = NonNull::new(raw).ok_or("Pinned DeepInfer GEMM did not return a CUDA owner")?;
        Ok(Self { owner, rows })
    }

    /// `d[m, vocab] (+)= a[m, k] b[vocab, k]^T` with `d` row-strided.
    pub(crate) fn launch(&self, a: &crate::layer0::Buffer, b: &crate::layer0::Buffer,
        d: &ds41f_sys::abi::Tensor) -> Result<(), String>
    {
        // Up to the exemplar rows (the draft buckets run fewer requests).
        if !a.shape.first().is_some_and(|&rows| (1..=self.rows).contains(&rows)) || !a.is_device() || !b.is_device() {
            return Err("Pinned DeepInfer GEMM requires its admitted device rows".into());
        }
        let stream = ds41f_shim::stream::entry("d41f_native_head_launch_strided")?;
        if stream.is_null() || stream != cudamem::copy_stream() {
            return Err("Pinned DeepInfer GEMM requires the model stream".into());
        }
        let mut d = *d;
        // SAFETY: the owner is live and every descriptor names live device storage.
        let code = unsafe {
            ffi::d41f_native_head_launch_strided(self.owner.as_ptr(), a.ptr(), b.ptr(), &mut d, stream)
        };
        if code != status::OK {
            return Err(format!("d41f_native_head_launch_strided: {}", last_error()));
        }
        Ok(())
    }
}

impl Drop for PinnedHeadGemm {
    fn drop(&mut self) {
        // SAFETY: this is the unique Rust owner of the C++ handle.
        unsafe { ffi::d41f_native_head_destroy(self.owner.as_ptr()) };
    }
}

impl NativeHead {
    pub(super) fn requested() -> bool {
        static REQUESTED: OnceLock<bool> = OnceLock::new();
        *REQUESTED.get_or_init(|| {
            ARTIFACTS
                .iter()
                .any(|spec| std::env::var_os(spec.env).is_some())
        })
    }

    pub(super) fn load(geo: &Geo) -> Result<Option<Self>, String> {
        let mut kernels = Vec::new();
        for spec in &ARTIFACTS {
            let Some(directory) = std::env::var_os(spec.env) else {
                continue;
            };
            if (geo.vocab, geo.hidden) != (VOCAB, HIDDEN)
                || !cudamem::device_mode()
                || ds41f_shim::stream::legacy_build()
                || !head_f32_enabled()?
            {
                return Err(
                    "Pinned DeepInfer head requires the DSV41F device model and DS41F_HEAD_F32=1"
                        .into(),
                );
            }
            kernels.push(LoadedArtifact::load(
                spec,
                &Path::new(&directory).join("kernel.cubin"),
            )?);
        }
        Ok((!kernels.is_empty()).then_some(Self { kernels }))
    }

    pub(super) fn launch(
        &mut self,
        rows: usize,
        input: &Buffer,
        weight: &Buffer,
        out: &Buffer,
    ) -> Result<(), String> {
        let artifact = self
            .kernels
            .iter_mut()
            .find(|artifact| artifact.spec.rows.contains(&rows))
            .ok_or_else(|| format!("No verified DeepInfer head cubin loaded for {rows} rows"))?;
        artifact.launch(input, weight, out)
    }

    pub(super) fn report(&self) -> Value {
        Value::Array(self.kernels.iter().map(LoadedArtifact::report).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artifact_admission_covers_proven_shapes_once() {
        let rows: Vec<_> = ARTIFACTS
            .iter()
            .flat_map(|artifact| artifact.rows)
            .copied()
            .collect();
        assert_eq!(rows, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 17, 18, 19, 20, 21, 22, 23,
            25, 26, 27, 28, 29, 30, 31, 256, 512, 1024, 48, 96, 144, 192, 160, 40, 80, 120]);
        for unproven in [0, 33, 64, 1025] {
            assert!(!rows.contains(&unproven));
        }
    }
}
