//! The kit: where the competitor's artifacts for one run are, with their sha256.
//!
//! `kit.json` is written by `scripts/mimo26f/p3-s1-kit.sh` (no device needed). Every library the engine
//! loads is named by role and checked twice before it is loaded: the file's sha256 against the kit, and
//! the competitor artifact it was made from against the pins compiled in here (the SGLang JIT modules are
//! used as they are; the CuTe DSL export objects are linked against the user's CuTe DSL runtime and
//! TVM-FFI, so their pin is the object's).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use super::fa4::{CombineKey, FwdKey};
use super::{Entry, Stage};
use crate::mimo::num::Sha256;
use crate::{Error, Result};

fn err(m: impl Into<String>) -> Error {
    Error::new(format!("kit: {}", m.into()))
}

/// The competitor artifact each role is made from (sha256 of the competitor's file).
pub fn source_pin(role: &str) -> Option<&'static str> {
    let fwd = |k: FwdKey| format!("fa4_fwd_{}", &k.file()[..8]);
    let comb = |k: CombineKey| format!("fa4_combine_{}", &k.file()[..8]);
    Some(match role {
        // SGLang 0.5.23 JIT modules of the competitor's cache (sm100a builds).
        "act_quant" => "2ffd4b9832246acfab673c5a09258ac7a0298e25d65c3354ab46fd3b0a50c535",
        "rope" => "44e73b4bff2b42827cc3df1f7bc3548c7dcd2266c2326becfb0a8bf022e7af88",
        "kv_store_ga" => "399fcd216c2794262e225b97d3110ebabee01e611d486332de5a518008b2fdf6",
        "silu_and_mul" => "89b488f63c751f8d891ad3f598e8eb1ab0389c4101ac2ae014404a41d748055c",
        // FlashInfer 0.7.2 CuTe DSL norm export objects (cubins pinned by the CPU regeneration).
        "rmsnorm" => "4a1f970590aff993f30581746fc2926fef41fb9d8b25e96b6f75ffb9b6699590",
        "fused_add_rmsnorm" => "6ea395cb83fef77b2c30ff9d8dc25c35e2ebf9339a301b18eadcd6d7746598af",
        // DeepGEMM TVM-FFI runtime (`_C.so`, DeepGEMM 0.2.2 release build).
        "deepgemm" => "07577179e26167d7d4af8a9a49b4cc4f96d417ab7303890f10fb53d7396cf6f6",
        r if r == fwd(FwdKey::Ga9f634a1d) => "87fe2a2f700734f2cccc7ab3a4b4370950645dd9270ffc5201790a0a8dfeac87",
        r if r == fwd(FwdKey::Ga7e752f2e) => "f87d670450f09919b10aca47d70f4429f9d8595c5d25dfcc3472b2b49025f29c",
        r if r == fwd(FwdKey::Ga5b891df4) => "86f1df416e94a1de226c877a8a80d9611fc9770f58830bda482338e7bbf76048",
        r if r == fwd(FwdKey::Ga3a0449aa) => "04b1ff3c5ec7c4ce8971ed50755a180385cad21cb04ed4ed55c1de9b6537a1ef",
        r if r == comb(CombineKey::C354c4977) => "efce3afb0b848b872a299f783e64e6eb0929050d782a95ccf8496182b475f2fd",
        r if r == comb(CombineKey::C7094b0ad) => "120a07dc2a7f4538cde864e9bcf4b52c56913aaa242b60a35afde820dfd4deef",
        // S2: the sliding-window layers, the MoE layers and the DP gather.
        "kv_store_swa" => "a5bc7f4db459efc64e185f8d7f18b06996f1cb1e19281d4096238481584b7028",
        r if r == fwd(FwdKey::Swa262c3e50) => "8d1c2524f3598b99aac67da236e3f6ee1cdb5a516025a8fa623330300f6566ff",
        "mxfp8_4t" => "08b83df711e1bda02abeaa21f10db58b670fd4a68cf5e045a4a290d01c9a1d50",
        "mxfp8_2t" => "65d3e11235c0db30e3cfbafb0b60927bf9c7a11d8f700335fcf0b2121f85c28f",
        // FlashInfer 0.7.2 JIT module of the competitor's cache (routing and finalize inside; the expert
        // GEMMs are trtllm-gen cubins it asks for through its cubin callback).
        "fused_moe" => "0f33eca8fd1ec9cbf3e2f79c4eaea7c249dcf3438a3af417850e9472d0b38530",
        "communicator" => "aadfb856a7a29134ea1dfca2a621e19877aef9d3233bb87670afb7872fa985f2",
        "custom_all_reduce" => "75a139f3aa438ccc706f23452f78ac57215a897f90d596abdcce55052bd83a0d",
        // The MTP verify's fused RoPE, value scale and KV write (SGLang 0.5.23 JIT `bf16_rope_scale_store`).
        "rope_scale_store" => "94a331c1262a2ea66a3a42fb4230176103ef3013a8c2ed3975637b546ce669c1",
        // The MTP accept kernels (SGLang 0.5.23 JIT `speculative_tree`, and `speculative_sampling` with vec 4
        // and deterministic, as the verify calls it for this vocabulary).
        "speculative_tree" => "a656f3756bdf442fef1e1969415aa89df717fc268f5c1fdf4f6ca1b4780112ae",
        "speculative_sampling" => "43065f89c9149648b6207f567ab3670e5834306484a360a7aabb44e0be37b3ba",
        // FlashInfer 0.7.2 JIT module `sampling` as the competitor's sampled verify built it (its top-k and top-p
        // renormalizations; the renormalization swap check only).
        "flashinfer_sampling" => "3e3e15a5ece75e119092866f64e4f2d40401eb2f8e41a83dc9c6236557603d8f",
        // S3: the sliding-window decode object.
        r if r == fwd(FwdKey::SwaE91f90fd) => "49d9d82ed078a311417b3a561fb43d461c86692bbfa5c26079ac0d42cae1bbb1",
        _ => return None,
    })
}

/// NCCL 2.30.7 of the competitor's venv (`nvidia/nccl/lib/libnccl.so.2`).
pub const NCCL_PIN: &str = "618968ee277041751512e619190132a9bdf351c3ce7129c73484f6ef441ad692";
/// The Triton router cubin of the competitor's cache (generic-M variant).
pub const ROUTER_CUBIN_PIN: &str = "319759c8b172ef8410501366cbbd9e4b0f429652f97f489290b18ec70774d737";
/// The same cubin as the release asset carries it: the build host's directories in its line tables (and nothing
/// else) are overwritten with underscores (scripts/mimo26f/p4-assemble-kernels.py).
pub const ROUTER_CUBIN_RELEASE_PIN: &str = "11be0bad95304c86cc6235f7d26db61a6e2dc7d668fe2d4a52fbf633f7e149cb";

/// The TGV o_proj export object (CuTe DSL C export of SGLang's tactic 18, our CPU build whose cubin equals the
/// competitor's) the S3 kit's TGV library is linked from.
pub const TGV_OBJECT_PIN: &str = "8ddb1bcad4f15775ad2863dedf6acfcf921e1d5f55fc27799dadabe91627f70c";
/// The CuTe DSL runtime (nvidia-cutlass-dsl 4.8.0, cu13) the TGV library imports its CUDA entry points from.
pub const CUTE_RUNTIME_PIN: &str = "e1fd67130827e49253c43c0a9997712eff78c82f1a066d80d583c439424fefd5";

/// The torch libraries of the competitor's venv (torch 2.14.1+cu130) the sampler shim is built against and
/// runs with: they must be in the preload list with these sha256s.
pub const TORCH_LIB_PINS: [(&str, &str); 5] = [
    ("libc10.so", "d8bcc0e6cc3d0b78875b32d04f13887b23e042aaaad4f5b2e399e18237d59234"),
    ("libc10_cuda.so", "82c0926b881dc5626b9f1b28bacccbf098a71321305098fda8f1248c4c0175e5"),
    ("libtorch_cpu.so", "cda140dde94c6160710e3266ba0e05429649c08c25d80a5e6dc5329adf660c83"),
    ("libtorch_cuda.so", "20748ec5b2061ebb02b44c32d809ce5cb84094791ace0d240c199823d9002ab1"),
    ("libtorch.so", "745bf5b70c96b7bc369292449f2dec3284f435e99c0ada242bbfc7e6ade88872"),
];
/// `torch/version.py` of that venv (`__version__ = '2.14.1+cu130'`).
pub const TORCH_VERSION_PY_PIN: &str = "86bad1aa31351afc840c225024f16a76b6821c354ed618df523d4554f26d16e0";
/// The torch version the shim reports (its compile-time `TORCH_VERSION_MAJOR.MINOR.PATCH`).
pub const TORCH_VERSION: &str = "2.14.1";
/// The sampler shim's source, as this binary was built with it (the kit's library must be built from it).
pub const SAMPLER_SOURCE: &[u8] = include_bytes!("../../../../native/torch_sampler/mimo26f_torch_sampler.cpp");

/// The S4 files: the torch sampler shim and the torch version file it was built against.
#[derive(Clone, Debug)]
pub struct S4Files {
    pub sampler: KitFile,
    pub torch_version_py: KitFile,
}

/// The S3 files: the TGV library (C ABI, not TVM-FFI) and the runtime it links.
#[derive(Clone, Debug)]
pub struct S3Files {
    pub tgv: KitFile,
    pub cute_runtime: KitFile,
}

/// The S2 files that are not TVM-FFI libraries.
#[derive(Clone, Debug)]
pub struct S2Files {
    pub nccl: KitFile,
    pub router_cubin: KitFile,
    /// The vendored trtllm-gen cubin directory the fused MoE's cubin callback serves from (each file is
    /// checked against the sha256 the library asks for).
    pub flashinfer_cubins: PathBuf,
}

/// The MTP draft graph's Triton rotation cubin (`rotate_input_ids_kernel`, the select variant; build-rotate-triton.py):
/// absolute source paths (the competitor's cache) and the release form.
pub const ROTATE_CUBIN_PINS: [&str; 2] = [
    "1c6b8143f74d58c59f2cf400a586827b10a0b99a8d349305b4b6474c00f1d145",
    "4a3aa888d246ec5c368e3344859f9d83c0aca3c087667bba1d4ff99050a29849",
];
/// The MTP draft graph's Triton prepare cubins (`fill_draft_extend_prepare_buffers_kernel`; build-fill-triton.py)
/// by variant: (variant, absolute-path build, release build).
pub const FILL_CUBIN_PINS: &[(&str, &str, &str)] = &[
    ("tdrdbd", "6c85578c63b77fed6dba6fe7905920d1fce6b060808be978a2d22d88fe06b2ec", "2bcfe3c2bdb5ea12aeb1c5cb7c7fe31ff51aab4eeccd0203c135cac6154e5564"),
    ("tdrdbn", "6c85578c63b77fed6dba6fe7905920d1fce6b060808be978a2d22d88fe06b2ec", "2bcfe3c2bdb5ea12aeb1c5cb7c7fe31ff51aab4eeccd0203c135cac6154e5564"),
    ("tdrnbd", "6c85578c63b77fed6dba6fe7905920d1fce6b060808be978a2d22d88fe06b2ec", "2bcfe3c2bdb5ea12aeb1c5cb7c7fe31ff51aab4eeccd0203c135cac6154e5564"),
    ("tdrnbn", "6c85578c63b77fed6dba6fe7905920d1fce6b060808be978a2d22d88fe06b2ec", "2bcfe3c2bdb5ea12aeb1c5cb7c7fe31ff51aab4eeccd0203c135cac6154e5564"),
    ("tnr1b1", "6e70501bc78207213d5b5a9c65471315bf738dac6e8b75ccc3a648156b154bc7", "3e24ae34fcf5a66f4d24a58d18cb0b3bd82b2b096d2814788a5d285fcac6eda3"),
    ("tnr1bd", "3ecdd4b789fec9e6982ea944a996593f01de246b746b59fc391535263638e971", "0df205a392f98ed8f525ed7e55af580966e28113daeed156dc56a2434767ebe2"),
    ("tnr1bn", "3ecdd4b789fec9e6982ea944a996593f01de246b746b59fc391535263638e971", "0df205a392f98ed8f525ed7e55af580966e28113daeed156dc56a2434767ebe2"),
    ("tnrnbd", "a393682395cc609d78a9936bd5607438f5a4de782dc1205e02150841a3b823c7", "e7beba98f8abb03ecd573b005c66e4709e6d871e4fe59396301f1d4fc7e758da"),
    ("tnrnbn", "a393682395cc609d78a9936bd5607438f5a4de782dc1205e02150841a3b823c7", "e7beba98f8abb03ecd573b005c66e4709e6d871e4fe59396301f1d4fc7e758da"),
];

/// One Triton cubin of the MTP draft graph: the file, its kernel, its dynamic shared memory, warps and the PTX
/// entry's parameter count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TritonCubin {
    pub file: KitFile,
    pub function: String,
    pub shared: u32,
    pub warps: u32,
    pub params: usize,
}

/// The MTP draft graph's Triton cubins: the rotation and the prepare by variant (see
/// [`super::FillLaunch::variant`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MtpFiles {
    pub rotate: TritonCubin,
    pub fill: BTreeMap<String, TritonCubin>,
}

fn triton_cubin(v: &Value, what: &str, function: &str, pins: &[&str]) -> Result<TritonCubin> {
    let file = kit_file(v, what)?;
    if !pins.contains(&file.sha256.as_str()) {
        return Err(err(format!("{what}: sha256 {} is not a pinned build", file.sha256)));
    }
    let num = |k: &str| v.get(k).and_then(Value::as_u64).ok_or_else(|| err(format!("{what}: no {k}")));
    if v.get("function").and_then(Value::as_str) != Some(function) {
        return Err(err(format!("{what}: the function is not {function}")));
    }
    let (shared, warps, params) = (num("shared")?, num("warps")?, num("params")?);
    if warps != 4 || shared > 48 * 1024 {
        return Err(err(format!("{what}: {warps} warps, {shared} bytes of shared memory")));
    }
    Ok(TritonCubin { file, function: function.to_string(), shared: shared as u32, warps: warps as u32, params: params as usize })
}

fn mtp_files(v: &Value) -> Result<MtpFiles> {
    let rotate = triton_cubin(v.get("rotate").ok_or_else(|| err("mtp_triton: no rotate"))?, "mtp_triton rotate", "rotate_input_ids_kernel", &ROTATE_CUBIN_PINS)?;
    if rotate.params != 7 {
        return Err(err("mtp_triton rotate: the select variant takes 7 parameters"));
    }
    let mut fill = BTreeMap::new();
    for (name, e) in v.get("fill").and_then(Value::as_object).ok_or_else(|| err("mtp_triton: no fill"))? {
        let pins: Vec<&str> = FILL_CUBIN_PINS.iter().filter(|p| p.0 == name).flat_map(|p| [p.1, p.2]).collect();
        let c = triton_cubin(e, &format!("mtp_triton fill {name}"), "fill_draft_extend_prepare_buffers_kernel", &pins)?;
        fill.insert(name.clone(), c);
    }
    Ok(MtpFiles { rotate, fill })
}

/// A file of the kit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KitFile {
    pub path: PathBuf,
    pub sha256: String,
}

/// The parsed kit.
#[derive(Clone, Debug)]
pub struct Kit {
    pub root: PathBuf,
    pub stage: Stage,
    /// Present on an S2 or S3 kit.
    pub s2: Option<S2Files>,
    /// Present on an S3 or S4 kit.
    pub s3: Option<S3Files>,
    /// Present on an S4 kit.
    pub s4: Option<S4Files>,
    /// role -> (library, the competitor artifact's sha256).
    pub libraries: BTreeMap<String, (KitFile, String)>,
    /// Loaded globally, in this order, before any library (cuBLAS, torch for the DeepGEMM runtime, TVM-FFI).
    pub preload: Vec<KitFile>,
    pub tvm_ffi: KitFile,
    pub cublas: KitFile,
    pub cublaslt: KitFile,
    /// The DeepGEMM runtime package directory (its `include/` is what the runtime keys against).
    pub deepgemm_package: PathBuf,
    pub cuda_home: PathBuf,
    /// The DeepGEMM AOT cache the run must use as `DG_JIT_CACHE_DIR` (no compile at run time).
    pub deepgemm_cache: PathBuf,
    /// The MTP draft graph's Triton cubins (an S5 kit's `mtp_triton`), when present.
    pub mtp: Option<MtpFiles>,
}

pub fn file_sha256(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).map_err(|e| err(format!("read {}: {e}", path.display())))?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok(h.finish_hex())
}

fn kit_file(v: &Value, what: &str) -> Result<KitFile> {
    let path = v.get("path").and_then(Value::as_str).ok_or_else(|| err(format!("{what}: no path")))?;
    let sha256 = v.get("sha256").and_then(Value::as_str).ok_or_else(|| err(format!("{what}: no sha256")))?;
    let path = PathBuf::from(path);
    if !path.is_absolute() || sha256.len() != 64 {
        return Err(err(format!("{what}: absolute path and a 64-digit sha256 required")));
    }
    Ok(KitFile { path, sha256: sha256.to_string() })
}

impl Kit {
    /// Parses `kit.json` and checks every role against the compiled pins (no file is read yet).
    pub fn parse(root: &Path, text: &str) -> Result<Kit> {
        let v: Value = serde_json::from_str(text).map_err(|e| err(format!("kit.json: {e}")))?;
        if v.get("kind").and_then(Value::as_str) != Some("MIMO26F_P3_KIT") {
            return Err(err("kit.json: kind is not MIMO26F_P3_KIT"));
        }
        let libs = v.get("libraries").and_then(Value::as_object).ok_or_else(|| err("no libraries"))?;
        let mut libraries = BTreeMap::new();
        for (role, e) in libs {
            let pin = source_pin(role).ok_or_else(|| err(format!("unknown role {role}")))?;
            let source = e.get("source_sha256").and_then(Value::as_str).unwrap_or("");
            if source != pin {
                return Err(err(format!("{role}: made from {source}, the pin is {pin}")));
            }
            libraries.insert(role.clone(), (kit_file(e, role)?, source.to_string()));
        }
        let stage = match v.get("stage").and_then(Value::as_str) {
            None | Some("s1") => Stage::S1,
            Some("s2") => Stage::S2,
            Some("s3") => Stage::S3,
            Some("s4") => Stage::S4,
            Some("s5") => Stage::S5,
            Some(other) => return Err(err(format!("unknown stage {other}"))),
        };
        for entry in Entry::of_stage(stage) {
            if !libraries.contains_key(&entry.role()) {
                return Err(err(format!("no library for {}", entry.role())));
            }
        }
        let preload = v
            .get("preload")
            .and_then(Value::as_array)
            .ok_or_else(|| err("no preload list"))?
            .iter()
            .enumerate()
            .map(|(i, p)| kit_file(p, &format!("preload {i}")))
            .collect::<Result<Vec<_>>>()?;
        let dg = v.get("deepgemm").ok_or_else(|| err("no deepgemm section"))?;
        let dir = |k: &str| -> Result<PathBuf> {
            let p = PathBuf::from(dg.get(k).and_then(Value::as_str).ok_or_else(|| err(format!("deepgemm: no {k}")))?);
            if p.is_absolute() {
                Ok(p)
            } else {
                Err(err(format!("deepgemm: {k} must be absolute")))
            }
        };
        let pinned = |k: &str, pin: &str| -> Result<KitFile> {
            let f = kit_file(v.get(k).ok_or_else(|| err(format!("a {} kit needs {k}", stage.name())))?, k)?;
            if f.sha256 != pin {
                return Err(err(format!("{k}: sha256 {}, the pin is {pin}", f.sha256)));
            }
            Ok(f)
        };
        let s3 = if stage.decodes() {
            let t = v.get("tgv").ok_or_else(|| err("an S3 kit needs tgv"))?;
            let tgv = kit_file(t, "tgv")?;
            let source = t.get("source_sha256").and_then(Value::as_str).unwrap_or("");
            if source != TGV_OBJECT_PIN {
                return Err(err(format!("tgv: made from {source}, the pin is {TGV_OBJECT_PIN}")));
            }
            Some(S3Files { tgv, cute_runtime: pinned("cute_runtime", CUTE_RUNTIME_PIN)? })
        } else {
            None
        };
        let s4 = if stage.samples() {
            let s = v.get("sampler").ok_or_else(|| err("an S4 kit needs sampler"))?;
            let sampler = kit_file(s, "sampler")?;
            let source = s.get("source_sha256").and_then(Value::as_str).unwrap_or("");
            let mut h = Sha256::new();
            h.update(SAMPLER_SOURCE);
            let want = h.finish_hex();
            if source != want {
                return Err(err(format!("sampler: built from source {source}, this binary's source is {want}")));
            }
            if s.get("torch_version").and_then(Value::as_str) != Some(TORCH_VERSION) {
                return Err(err(format!("sampler: built against torch {:?}, the pin is {TORCH_VERSION}", s.get("torch_version"))));
            }
            let torch_version_py = pinned("torch_version_py", TORCH_VERSION_PY_PIN)?;
            for (name, pin) in TORCH_LIB_PINS {
                let f = preload.iter().find(|f| f.path.file_name().and_then(|n| n.to_str()) == Some(name));
                match f {
                    Some(f) if f.sha256 == pin => {}
                    Some(f) => return Err(err(format!("preload {name}: sha256 {}, the torch pin is {pin}", f.sha256))),
                    None => return Err(err(format!("an S4 kit preloads {name} (the sampler's torch)"))),
                }
            }
            Some(S4Files { sampler, torch_version_py })
        } else {
            None
        };
        let s2 = if stage.multi_rank() {
            let cubins = PathBuf::from(
                v.get("flashinfer_cubins").and_then(Value::as_str).ok_or_else(|| err(format!("a {} kit needs flashinfer_cubins", stage.name())))?,
            );
            if !cubins.is_absolute() {
                return Err(err("flashinfer_cubins must be absolute"));
            }
            let router_cubin = pinned("router_cubin", ROUTER_CUBIN_PIN).or_else(|e| pinned("router_cubin", ROUTER_CUBIN_RELEASE_PIN).map_err(|_| e))?;
            Some(S2Files { nccl: pinned("nccl", NCCL_PIN)?, router_cubin, flashinfer_cubins: cubins })
        } else {
            None
        };
        Ok(Kit {
            root: root.to_path_buf(),
            stage,
            s2,
            s3,
            s4,
            libraries,
            preload,
            tvm_ffi: kit_file(v.get("tvm_ffi").ok_or_else(|| err("no tvm_ffi"))?, "tvm_ffi")?,
            cublas: kit_file(v.get("cublas").ok_or_else(|| err("no cublas"))?, "cublas")?,
            cublaslt: kit_file(v.get("cublaslt").ok_or_else(|| err("no cublaslt"))?, "cublaslt")?,
            deepgemm_package: dir("package")?,
            cuda_home: dir("cuda_home")?,
            deepgemm_cache: dir("cache")?,
            mtp: match v.get("mtp_triton") {
                Some(m) if stage == Stage::S5 => Some(mtp_files(m)?),
                Some(_) => return Err(err("mtp_triton belongs to an S5 kit")),
                None => None,
            },
        })
    }

    pub fn open(root: &Path) -> Result<Kit> {
        let path = root.join("kit.json");
        let text = std::fs::read_to_string(&path).map_err(|e| err(format!("read {}: {e}", path.display())))?;
        Kit::parse(root, &text)
    }

    /// Every file the kit names, with its expected sha256.
    pub fn files(&self) -> Vec<&KitFile> {
        let mut v: Vec<&KitFile> = self.preload.iter().collect();
        v.extend([&self.tvm_ffi, &self.cublas, &self.cublaslt]);
        v.extend(self.libraries.values().map(|(f, _)| f));
        if let Some(s2) = &self.s2 {
            v.extend([&s2.nccl, &s2.router_cubin]);
        }
        if let Some(s3) = &self.s3 {
            v.extend([&s3.tgv, &s3.cute_runtime]);
        }
        if let Some(s4) = &self.s4 {
            v.extend([&s4.sampler, &s4.torch_version_py]);
        }
        if let Some(m) = &self.mtp {
            v.push(&m.rotate.file);
            v.extend(m.fill.values().map(|c| &c.file));
        }
        v
    }

    /// Reads every file and compares its sha256 with the kit (before anything is loaded).
    pub fn verify(&self) -> Result<usize> {
        for f in self.files() {
            let got = file_sha256(&f.path)?;
            if got != f.sha256 {
                return Err(err(format!("{}: sha256 {got}, the kit says {}", f.path.display(), f.sha256)));
            }
        }
        Ok(self.files().len())
    }

    pub fn library(&self, role: &str) -> Result<&KitFile> {
        self.libraries.get(role).map(|(f, _)| f).ok_or_else(|| err(format!("no library for {role}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample(override_role: Option<(&str, &str)>) -> String {
        sample_stage(Stage::S1, override_role)
    }

    fn sample_stage(stage: Stage, override_role: Option<(&str, &str)>) -> String {
        let mut libs = serde_json::Map::new();
        for e in Entry::of_stage(stage) {
            let role = e.role();
            let mut pin = source_pin(&role).unwrap().to_string();
            if let Some((r, p)) = override_role {
                if r == role {
                    pin = p.to_string();
                }
            }
            libs.insert(role.clone(), json!({"path": format!("/k/{role}.so"), "sha256": "0".repeat(64), "source_sha256": pin}));
        }
        let f = |p: &str| json!({"path": p, "sha256": "1".repeat(64)});
        let mut v = json!({"kind": "MIMO26F_P3_KIT", "libraries": libs, "preload": [f("/t/libc10.so")], "tvm_ffi": f("/t/libtvm_ffi.so"),
               "cublas": f("/c/libcublas.so.13"), "cublaslt": f("/c/libcublasLt.so.13"),
               "deepgemm": {"package": "/d", "cuda_home": "/usr/local/cuda-13.0", "cache": "/d/aot"}});
        if stage.multi_rank() {
            v["stage"] = json!(stage.name());
            v["nccl"] = json!({"path": "/n/libnccl.so.2", "sha256": NCCL_PIN});
            v["router_cubin"] = json!({"path": "/r/router.cubin", "sha256": ROUTER_CUBIN_PIN});
            v["flashinfer_cubins"] = json!("/v/cubins");
        }
        if stage.samples() {
            let mut h = Sha256::new();
            h.update(SAMPLER_SOURCE);
            v["sampler"] = json!({"path": "/k/libmimo26f_torch_sampler.so", "sha256": "5".repeat(64), "source_sha256": h.finish_hex(),
                                  "torch_version": TORCH_VERSION});
            v["torch_version_py"] = json!({"path": "/t/version.py", "sha256": TORCH_VERSION_PY_PIN});
            v["preload"] = json!(TORCH_LIB_PINS.iter().map(|(n, p)| json!({"path": format!("/t/{n}"), "sha256": p})).collect::<Vec<_>>());
        }
        if stage.decodes() {
            v["tgv"] = json!({"path": "/k/libmimo26f_tgv_t18.so", "sha256": "4".repeat(64), "source_sha256": TGV_OBJECT_PIN});
            v["cute_runtime"] = json!({"path": "/r/libcute_dsl_runtime.so", "sha256": CUTE_RUNTIME_PIN});
        }
        v.to_string()
    }

    #[test]
    fn a_kit_names_every_entry_with_its_pin() {
        let k = Kit::parse(Path::new("/k"), &sample(None)).unwrap();
        assert_eq!(k.libraries.len(), Entry::all().len());
        assert_eq!(k.files().len(), Entry::all().len() + 4);
        assert!(Kit::parse(Path::new("/k"), &sample(Some(("rope", &"2".repeat(64))))).is_err());
    }

    #[test]
    fn an_s2_kit_needs_the_s2_roles_and_files() {
        let k = Kit::parse(Path::new("/k"), &sample_stage(Stage::S2, None)).unwrap();
        assert_eq!((k.stage, k.libraries.len()), (Stage::S2, Entry::of_stage(Stage::S2).len()));
        assert_eq!(k.files().len(), Entry::of_stage(Stage::S2).len() + 6);
        // An S1 kit relabelled s2 lacks the S2 roles.
        let mut s1: serde_json::Value = serde_json::from_str(&sample(None)).unwrap();
        s1["stage"] = json!("s2");
        assert!(Kit::parse(Path::new("/k"), &s1.to_string()).unwrap_err().to_string().contains("no library for kv_store_swa"));
        let mut bad: serde_json::Value = serde_json::from_str(&sample_stage(Stage::S2, None)).unwrap();
        bad["nccl"]["sha256"] = json!("3".repeat(64));
        assert!(Kit::parse(Path::new("/k"), &bad.to_string()).is_err());
    }

    #[test]
    fn an_s3_kit_needs_the_decode_object_and_the_tgv_library() {
        let k = Kit::parse(Path::new("/k"), &sample_stage(Stage::S3, None)).unwrap();
        assert_eq!((k.stage, k.libraries.len()), (Stage::S3, Entry::of_stage(Stage::S3).len()));
        assert_eq!(k.files().len(), Entry::of_stage(Stage::S3).len() + 8);
        assert!(k.s2.is_some() && k.s3.is_some());
        // An S2 kit relabelled s3 lacks the decode object.
        let mut s2: serde_json::Value = serde_json::from_str(&sample_stage(Stage::S2, None)).unwrap();
        s2["stage"] = json!("s3");
        assert!(Kit::parse(Path::new("/k"), &s2.to_string()).unwrap_err().to_string().contains("no library for fa4_fwd_e91f90fd"));
        for (key, field) in [("tgv", "source_sha256"), ("cute_runtime", "sha256")] {
            let mut bad: serde_json::Value = serde_json::from_str(&sample_stage(Stage::S3, None)).unwrap();
            bad[key][field] = json!("5".repeat(64));
            assert!(Kit::parse(Path::new("/k"), &bad.to_string()).is_err(), "{key}");
        }
    }
    #[test]
    fn an_s4_kit_needs_the_sampler_built_from_this_source_and_the_pinned_torch() {
        let k = Kit::parse(Path::new("/k"), &sample_stage(Stage::S4, None)).unwrap();
        assert_eq!((k.stage, k.libraries.len()), (Stage::S4, Entry::of_stage(Stage::S4).len()));
        assert_eq!(k.files().len(), Entry::of_stage(Stage::S4).len() + 14);
        let good: serde_json::Value = serde_json::from_str(&sample_stage(Stage::S4, None)).unwrap();
        let mut bad = good.clone();
        bad["sampler"]["source_sha256"] = json!("6".repeat(64));
        assert!(Kit::parse(Path::new("/k"), &bad.to_string()).unwrap_err().to_string().contains("this binary's source"));
        let mut bad = good.clone();
        bad["sampler"]["torch_version"] = json!("2.14.0");
        assert!(Kit::parse(Path::new("/k"), &bad.to_string()).is_err());
        let mut bad = good.clone();
        bad["preload"][3]["sha256"] = json!("7".repeat(64));
        assert!(Kit::parse(Path::new("/k"), &bad.to_string()).unwrap_err().to_string().contains("libtorch_cuda.so"));
        let mut bad = good;
        bad.as_object_mut().unwrap().remove("sampler");
        assert!(Kit::parse(Path::new("/k"), &bad.to_string()).is_err());
    }

    /// The kit in the directory `IG_MIMO26F_KIT_CHECK` names, when it is set (a CPU check of a built kit before a
    /// GPU run): it parses against this binary's pins and every file has its sha256; with the draft graph's
    /// cubins, every prepare variant the engine launches is there.
    #[test]
    fn the_kit_named_for_a_check_parses_and_verifies() {
        let Some(dir) = std::env::var_os("IG_MIMO26F_KIT_CHECK") else { return };
        let k = Kit::open(Path::new(&dir)).unwrap();
        let n = k.verify().unwrap();
        if let Some(m) = &k.mtp {
            let names: Vec<&str> = FILL_CUBIN_PINS.iter().map(|p| p.0).collect();
            assert_eq!(m.fill.keys().map(String::as_str).collect::<Vec<_>>(), names);
        }
        println!("KIT_CHECK_OK files={n} mtp={}", k.mtp.is_some());
    }

    /// An S5 kit may name the draft graph's Triton cubins: the rotation and the prepare variants, each a pinned
    /// build of its kernel with 4 warps; they join the kit's files. A cubin that is not pinned, of another kernel
    /// or warp count, or a section in a kit of another stage, is refused.
    #[test]
    fn an_s5_kit_may_name_the_draft_graph_cubins() {
        let good: serde_json::Value = serde_json::from_str(&sample_stage(Stage::S5, None)).unwrap();
        let plain = Kit::parse(Path::new("/k"), &good.to_string()).unwrap();
        assert!(plain.mtp.is_none());
        let cubin = |sha: &str, function: &str, warps: u64| json!({"path": "/m/x.cubin", "sha256": sha, "function": function, "shared": 0, "warps": warps, "params": 7});
        let rotate = cubin(ROTATE_CUBIN_PINS[1], "rotate_input_ids_kernel", 4);
        let mut with = good.clone();
        with["mtp_triton"] = json!({"rotate": rotate, "fill": {}});
        let k = Kit::parse(Path::new("/k"), &with.to_string()).unwrap();
        let m = k.mtp.as_ref().unwrap();
        assert_eq!((m.rotate.warps, m.rotate.params, m.fill.len()), (4, 7, 0));
        assert_eq!(k.files().len(), plain.files().len() + 1);
        for (i, &(variant, abs, rel)) in FILL_CUBIN_PINS.iter().enumerate() {
            let mut v = with.clone();
            v["mtp_triton"]["fill"][variant] = cubin(if i % 2 == 0 { abs } else { rel }, "fill_draft_extend_prepare_buffers_kernel", 4);
            assert_eq!(Kit::parse(Path::new("/k"), &v.to_string()).unwrap().mtp.unwrap().fill.len(), 1, "{variant}");
        }
        let bad = |edit: &dyn Fn(&mut serde_json::Value)| {
            let mut v = with.clone();
            edit(&mut v);
            Kit::parse(Path::new("/k"), &v.to_string()).is_err()
        };
        assert!(bad(&|v| v["mtp_triton"]["rotate"]["sha256"] = json!("7".repeat(64))));
        assert!(bad(&|v| v["mtp_triton"]["rotate"]["function"] = json!("fill_draft_extend_prepare_buffers_kernel")));
        assert!(bad(&|v| v["mtp_triton"]["rotate"]["warps"] = json!(8)));
        assert!(bad(&|v| v["mtp_triton"]["rotate"]["params"] = json!(9)));
        assert!(bad(&|v| v["mtp_triton"]["fill"]["tnr1b1"] = cubin(ROTATE_CUBIN_PINS[0], "fill_draft_extend_prepare_buffers_kernel", 4)));
        assert!(bad(&|v| v["mtp_triton"]["fill"]["tqr1b1"] = cubin(ROTATE_CUBIN_PINS[0], "fill_draft_extend_prepare_buffers_kernel", 4)));
        assert!(bad(&|v| {
            v["mtp_triton"].as_object_mut().unwrap().remove("fill");
        }));
        let mut s4: serde_json::Value = serde_json::from_str(&sample_stage(Stage::S4, None)).unwrap();
        s4["mtp_triton"] = with["mtp_triton"].clone();
        assert!(Kit::parse(Path::new("/k"), &s4.to_string()).is_err());
    }
}
