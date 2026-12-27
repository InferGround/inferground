//! Rank-owned FlashInfer BF16 Q/KV norms and fused residual boundaries.
use super::{host_error, kernel, r5_widen_on_decode_stream, sync_kernel_writes};
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use glm53f_kernels::glm53f::elementwise;
use glm53f_kernels::host::{DeviceBuf, Stream, current_device_index};
use serde_json::Value;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

const ROWS: usize = 64;
const HIDDEN: usize = crate::flash_contract::HIDDEN;
const Q: usize = crate::flash_contract::Q_LORA_RANK;
const K: usize = crate::flash_contract::KV_LORA_RANK;
pub(super) const PACKED: usize = Q + K;

pub(super) fn bf16_qkv_requested() -> Result<bool> {
    match std::env::var("GLM53F_R6_BF16_QKV_INPUT").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => Err(Error::new("GLM53F_R6_BF16_QKV_INPUT must be 0 or 1")),
    }
}

type Raw = *mut c_void;
type SetStream = unsafe extern "C" fn(i32, i32, Raw, *mut Raw) -> i32;
type Launch = unsafe extern "C" fn(
    Raw,
    SetStream,
    Raw,
    *const [Raw; 3],
    i32,
    i64,
    i64,
    *const [i64; 2],
    f64,
    i32,
) -> i32;

pub(super) struct ResidualWeights {
    pub(super) layers: Vec<[DeviceBuf; 2]>,
    pub(super) head: DeviceBuf,
}

struct Residual {
    weights: ResidualWeights,
    carried: DeviceBuf,
    contribution: DeviceBuf,
    plain: Raw,
    fused: Raw,
}

pub(super) struct Runtime {
    _modules: [Module; 3],
    _stream: Arc<Mutex<Stream>>,
    stream: usize,
    actor: ThreadId,
    rank: i32,
    weights: Vec<[DeviceBuf; 2]>,
    output: DeviceBuf,
    launch: Launch,
    set_stream: SetStream,
    // Indexed by Q/K and by strided/compact layout.
    entries: [[Raw; 2]; 2],
    eps: f64,
    max_rows: usize,
    residual: Option<Residual>,
}

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-native-qkv-norm: {message}"))
}

pub(crate) const CUTE_RUNTIME: &str = "libcute_dsl_runtime.so";

/// The directory to load `libcute_dsl_runtime.so` from: the norm directory's own copy when
/// it has one (measured stage layouts), else the CuTe DSL wheel of an installed tree,
/// `<kernels>/runtime/cutlass-dsl/nvidia_cutlass_dsl/cu13/lib` for `<kernels>/glm53f/norm`.
/// The release asset of the norm group leaves the 42 MiB runtime out because it is
/// byte-identical to that wheel's; the manifest's byte identity
/// check holds for either location.
pub(crate) fn cute_runtime_directory(directory: &Path) -> PathBuf {
    if std::fs::symlink_metadata(directory.join(CUTE_RUNTIME)).is_ok() {
        return directory.to_path_buf();
    }
    match directory.parent().and_then(Path::parent) {
        Some(kernels) => kernels.join("runtime/cutlass-dsl/nvidia_cutlass_dsl/cu13/lib"),
        None => directory.to_path_buf(),
    }
}

fn module(directory: &Path, manifest: &Value, file: &'static str) -> Result<Module> {
    let field = |key| {
        manifest["modules"][file][key]
            .as_u64()
            .ok_or_else(|| error(format!("missing {file} {key}")))
    };
    Module::open(
        directory,
        Identity {
            file,
            bytes: usize::try_from(field("bytes")?).map_err(error)?,
            fnv1a64: field("fnv1a64")?,
        },
    )
}

impl Runtime {
    pub(super) fn open(
        directory: &Path,
        owner: Arc<Mutex<Stream>>,
        weights: Vec<[DeviceBuf; 2]>,
        eps: f32,
        residual_weights: Option<ResidualWeights>,
    ) -> Result<Self> {
        Self::open_capacity(directory, owner, weights, eps, residual_weights, ROWS)
    }
    pub(super) fn open_capacity(
        directory: &Path,
        owner: Arc<Mutex<Stream>>,
        weights: Vec<[DeviceBuf; 2]>,
        eps: f32,
        residual_weights: Option<ResidualWeights>,
        max_rows: usize,
    ) -> Result<Self> {
        if !(1..=crate::serving_batch::MAX_STEP_ROWS).contains(&max_rows) {
            return Err(error("invalid explicit norm row budget"));
        }

        let rank = current_device_index();
        let stream = owner.lock().map_err(error)?.as_raw() as usize;
        if !(0..8).contains(&rank)
            || stream == 0
            || !eps.is_finite()
            || eps <= 0.0
            // 45 trunk layers, or 46 with the MTP layer 45 (or 11..=12 compact DSA layers).
            || !(45..=46).contains(&weights.len())
            || weights
                .iter()
                .any(|[q, k]| (q.bytes() != 0 && q.bytes() != Q * 2) || (k.bytes() != 0 && k.bytes() != K * 2))
        {
            return Err(error("invalid rank, BF16 norm weights or epsilon"));
        }
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).map_err(error)?)
                .map_err(error)?;
        if manifest["arch"] != "sm_100a" || manifest["tvm_ffi"] != "0.1.11" {
            return Err(error("wrong CuTe runtime identity"));
        }
        // First: libnormkernels.so names it as NEEDED and carries no RUNPATH, so the loader
        // binds that entry to the copy already loaded.
        let runtime = module(&cute_runtime_directory(directory), &manifest, CUTE_RUNTIME)?;
        let kernels = module(directory, &manifest, "libnormkernels.so")?;
        let adapter = module(directory, &manifest, "libnorm.so")?;
        if max_rows > 64 {
            let capacity = unsafe {
                std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(
                    adapter.symbol(b"r5_norm_capacity_rows\0")?,
                )
            };
            if unsafe { capacity() } < max_rows as i32 {
                return Err(error(
                    "native module capacity is smaller than the explicit row budget",
                ));
            }
        }

        let entries = [
            [
                kernels.symbol(b"__tvm_ffi_r5_norm_1536_1_0\0")?,
                kernels.symbol(b"__tvm_ffi_r5_norm_1536_1_1\0")?,
            ],
            [
                kernels.symbol(b"__tvm_ffi_r5_norm_512_1_0\0")?,
                kernels.symbol(b"__tvm_ffi_r5_norm_512_1_1\0")?,
            ],
        ];
        let residual = residual_weights
            .map(|weights| {
                if !(45..=46).contains(&weights.layers.len())
                    || weights.head.bytes() != HIDDEN * 2
                    || weights
                        .layers
                        .iter()
                        .flatten()
                        .any(|weight| weight.bytes() != HIDDEN * 2)
                {
                    return Err(error("invalid BF16 residual norm bank"));
                }
                Ok(Residual {
                    weights,
                    carried: DeviceBuf::alloc(max_rows * HIDDEN * 2).map_err(host_error)?,
                    contribution: DeviceBuf::alloc(max_rows * HIDDEN * 2).map_err(host_error)?,
                    plain: kernels.symbol(b"__tvm_ffi_r5_norm_4096_1_1\0")?,
                    fused: kernels.symbol(b"__tvm_ffi_r5_addnorm_4096_1_1\0")?,
                })
            })
            .transpose()?;
        let launch =
            unsafe { std::mem::transmute::<Raw, Launch>(adapter.symbol(b"r5_cute_bf16_norm\0")?) };
        let set_stream = unsafe {
            std::mem::transmute::<Raw, SetStream>(Module::process_symbol(b"TVMFFIEnvSetStream\0")?)
        };
        Ok(Self {
            _modules: [adapter, kernels, runtime],
            _stream: owner,
            stream,
            actor: thread::current().id(),
            rank,
            weights,
            output: DeviceBuf::alloc(max_rows * Q * 2).map_err(host_error)?,
            launch,
            set_stream,
            entries,
            eps: f64::from(eps),
            max_rows,
            residual,
        })
    }

    pub(super) fn uses_residual(&self) -> bool {
        self.residual.is_some()
    }

    fn residual(&self, stream: &Stream, rows: usize) -> Result<&Residual> {
        if self.actor != thread::current().id()
            || self.rank != current_device_index()
            || self.stream != stream.as_raw() as usize
            || !(1..=self.max_rows).contains(&rows)
        {
            return Err(error("foreign BF16 residual actor, stream or row count"));
        }
        self.residual
            .as_ref()
            .ok_or_else(|| error("BF16 residual was not prepared"))
    }

    fn flat(buffer: &DeviceBuf, rows: usize) -> DeviceBuf {
        DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), rows * HIDDEN * 2)
    }

    fn residual_launch(
        &self,
        stream: &Stream,
        owner: &Residual,
        rows: usize,
        weight: &DeviceBuf,
        fused: bool,
    ) -> Result<()> {
        let carry = owner.carried.ptr().cast_mut().cast();
        let contribution = owner.contribution.ptr().cast_mut().cast();
        let weight = weight.ptr().cast_mut().cast();
        let ptrs = if fused {
            [contribution, carry, weight]
        } else {
            [carry, weight, contribution]
        };
        let status = unsafe {
            (self.launch)(
                if fused { owner.fused } else { owner.plain },
                self.set_stream,
                stream.as_raw(),
                &ptrs,
                self.rank,
                rows as i64,
                HIDDEN as i64,
                &[HIDDEN as i64; 2],
                self.eps,
                i32::from(fused),
            )
        };
        if status != 0 {
            return Err(error(format!(
                "BF16 residual RMSNorm launch returned {status}"
            )));
        }
        Ok(())
    }

    pub(super) fn before_layer(
        &self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        let normalized = self.before_layer_bf16(stream, layer, rows, input)?;
        r5_widen_on_decode_stream(stream, &normalized, output, rows * HIDDEN).map_err(host_error)
    }

    pub(super) fn before_layer_bf16(
        &self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        input: &DeviceBuf,
    ) -> Result<DeviceBuf> {
        let owner = self.residual(stream, rows)?;
        let weight = &owner.weights.layers[usize::from(layer)][0];
        if layer == 0 {
            elementwise::narrow_f32_bf16_device(
                stream,
                input,
                &mut Self::flat(&owner.carried, rows),
                rows * HIDDEN,
            )
            .map_err(kernel)?;
        }
        self.residual_launch(stream, owner, rows, weight, layer != 0)?;
        Ok(Self::flat(&owner.contribution, rows))
    }

    pub(super) fn contribution_bf16(&self, stream: &Stream, rows: usize) -> Result<DeviceBuf> {
        Ok(Self::flat(&self.residual(stream, rows)?.contribution, rows))
    }

    /// The residual stream itself: the MTP pass writes its `eh_proj` output here
    /// before [`Self::start_bf16`] opens layer 78 on it.
    pub(super) fn carried_bf16(&self, stream: &Stream, rows: usize) -> Result<DeviceBuf> {
        Ok(Self::flat(&self.residual(stream, rows)?.carried, rows))
    }

    /// Open a fresh residual stream at `layer` from the values already in the carried
    /// buffer: `input_layernorm` without an add, as layer 0 does after its embedding copy.
    pub(super) fn start_bf16(
        &self,
        stream: &Stream,
        layer: u16,
        rows: usize,
    ) -> Result<DeviceBuf> {
        let owner = self.residual(stream, rows)?;
        let weight = owner
            .weights
            .layers
            .get(usize::from(layer))
            .ok_or_else(|| error("layer is outside the BF16 residual bank"))?;
        self.residual_launch(stream, owner, rows, &weight[0], false)?;
        Ok(Self::flat(&owner.contribution, rows))
    }

    /// Plain BF16 RMSNorm of `rows` compact rows, `input` to a distinct `output`, with the
    /// same 6144-wide kernel and epsilon as the residual stream (MTP `enorm`/`hnorm`).
    pub(super) fn plain_bf16(
        &self,
        stream: &Stream,
        rows: usize,
        input: &DeviceBuf,
        weight: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        let owner = self.residual(stream, rows)?;
        if input.bytes() < rows * HIDDEN * 2
            || output.bytes() < rows * HIDDEN * 2
            || weight.bytes() != HIDDEN * 2
            || input.ptr() == output.ptr()
        {
            return Err(error("plain BF16 norm extent or aliasing refused"));
        }
        let ptrs = [
            input.ptr().cast_mut().cast(),
            weight.ptr().cast_mut().cast(),
            output.ptr().cast_mut().cast(),
        ];
        let status = unsafe {
            (self.launch)(
                owner.plain,
                self.set_stream,
                stream.as_raw(),
                &ptrs,
                self.rank,
                rows as i64,
                HIDDEN as i64,
                &[HIDDEN as i64; 2],
                self.eps,
                0,
            )
        };
        if status != 0 {
            return Err(error(format!("plain BF16 RMSNorm launch returned {status}")));
        }
        Ok(())
    }

    /// The final fused add-norm with an explicit weight (MTP `shared_head.norm`).
    pub(super) fn final_norm_with(
        &self,
        stream: &Stream,
        rows: usize,
        weight: &DeviceBuf,
    ) -> Result<()> {
        let owner = self.residual(stream, rows)?;
        if weight.bytes() != HIDDEN * 2 {
            return Err(error("final norm weight extent refused"));
        }
        self.residual_launch(stream, owner, rows, weight, true)
    }

    pub(super) fn after_attention(
        &self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        self.save_contribution(stream, rows, input)?;
        self.after_attention_direct(stream, layer, rows, output)
    }

    pub(super) fn after_attention_direct(
        &self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        let normalized = self.after_attention_bf16(stream, layer, rows)?;
        r5_widen_on_decode_stream(stream, &normalized, output, rows * HIDDEN).map_err(host_error)
    }

    pub(super) fn after_attention_bf16(
        &self,
        stream: &Stream,
        layer: u16,
        rows: usize,
    ) -> Result<DeviceBuf> {
        let owner = self.residual(stream, rows)?;
        self.residual_launch(
            stream,
            owner,
            rows,
            &owner.weights.layers[usize::from(layer)][1],
            true,
        )?;
        Ok(Self::flat(&owner.contribution, rows))
    }

    pub(super) fn contribution_output(&self, stream: &Stream) -> Result<DeviceBuf> {
        let owner = self.residual(stream, 1)?;
        Ok(Self::flat(&owner.contribution, 1))
    }

    pub(super) fn save_contribution(
        &self,
        stream: &Stream,
        rows: usize,
        input: &DeviceBuf,
    ) -> Result<()> {
        let owner = self.residual(stream, rows)?;
        elementwise::narrow_f32_bf16_device(
            stream,
            input,
            &mut Self::flat(&owner.contribution, rows),
            rows * HIDDEN,
        )
        .map_err(kernel)
    }

    /// Materialize the unrounded sum for diagnostic readback and the retained final hidden row.
    pub(super) fn materialize(
        &self,
        stream: &Stream,
        rows: usize,
        output: &mut DeviceBuf,
        scratch: &mut DeviceBuf,
    ) -> Result<()> {
        let owner = self.residual(stream, rows)?;
        r5_widen_on_decode_stream(
            stream,
            &Self::flat(&owner.carried, rows),
            output,
            rows * HIDDEN,
        )
        .map_err(host_error)?;
        r5_widen_on_decode_stream(
            stream,
            &Self::flat(&owner.contribution, rows),
            scratch,
            rows * HIDDEN,
        )
        .map_err(host_error)?;
        elementwise::add_in_place_device(stream, output, scratch, rows * HIDDEN).map_err(kernel)
    }

    pub(super) fn final_norm(&self, stream: &Stream, rows: usize) -> Result<()> {
        let owner = self.residual(stream, rows)?;
        self.residual_launch(stream, owner, rows, &owner.weights.head, true)
    }

    pub(super) fn final_row(
        &self,
        stream: &Stream,
        rows: usize,
        row: usize,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        let owner = self.residual(stream, rows)?;
        if row >= rows {
            return Err(error("final norm row is outside the batch"));
        }
        let view = DeviceBuf::from_dev_ptr(
            owner.contribution.ptr_at(row * HIDDEN * 2).cast_mut(),
            HIDDEN * 2,
        );
        r5_widen_on_decode_stream(stream, &view, output, HIDDEN).map_err(host_error)
    }

    /// The first `count` final-norm rows widened to F32 in one launch: byte for byte what
    /// [`Self::final_row`] writes for rows `0..count`, one launch instead of `count`.
    pub(super) fn final_rows(
        &self,
        stream: &Stream,
        rows: usize,
        count: usize,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        let owner = self.residual(stream, rows)?;
        if count == 0 || count > rows {
            return Err(error("final norm rows are outside the batch"));
        }
        r5_widen_on_decode_stream(stream, &Self::flat(&owner.contribution, count), output, count * HIDDEN)
            .map_err(host_error)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn qkv(
        &self,
        stream: &Stream,
        layer: u16,
        rows: usize,
        packed: &DeviceBuf,
        query: &mut DeviceBuf,
        key: &mut DeviceBuf,
        output_bf16: bool,
    ) -> Result<()> {
        let output_bytes = if output_bf16 { 2 } else { 4 };
        if self.actor != thread::current().id()
            || self.rank != current_device_index()
            || self.stream != stream.as_raw() as usize
            || !(1..=self.max_rows).contains(&rows)
            || packed.bytes() != rows * PACKED * 2
            || query.bytes() != rows * Q * output_bytes
            || key.bytes() != rows * K * output_bytes
        {
            return Err(error("foreign actor, packed input or output extent"));
        }
        let weights = self
            .weights
            .get(usize::from(layer))
            .ok_or_else(|| error("layer is outside the BF16 norm bank"))?;
        let compact = usize::from(rows == 1);
        for (index, (offset, width, output)) in [(0, Q, query), (Q, K, key)].into_iter().enumerate()
        {
            let stride = if rows == 1 { width } else { PACKED };
            let scratch = DeviceBuf::from_dev_ptr(
                if output_bf16 {
                    output.ptr().cast_mut()
                } else {
                    self.output.ptr().cast_mut()
                },
                rows * width * 2,
            );
            let ptrs = [
                packed.ptr_at(offset * 2).cast_mut().cast(),
                weights[index].ptr().cast_mut().cast(),
                scratch.ptr().cast_mut().cast(),
            ];
            let status = unsafe {
                (self.launch)(
                    self.entries[index][compact],
                    self.set_stream,
                    stream.as_raw(),
                    &ptrs,
                    self.rank,
                    rows as i64,
                    width as i64,
                    &[stride as i64, width as i64],
                    self.eps,
                    0,
                )
            };
            if status != 0 {
                return Err(error(format!(
                    "layer {layer} width {width} launch returned {status}"
                )));
            }
            if !output_bf16 {
                r5_widen_on_decode_stream(stream, &scratch, output, rows * width)
                    .map_err(host_error)?;
            }
        }
        Ok(())
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let stream = Stream::from_raw(self.stream as Raw);
        if self.actor != thread::current().id()
            || self.rank != current_device_index()
            || sync_kernel_writes(&stream, "native FlashInfer BF16 Q/KV norm owners").is_err()
        {
            eprintln!("r5-native-qkv-norm: completion is unknown; aborting with owners live");
            std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn an_installed_norm_group_loads_the_cute_runtime_from_its_wheel() {
        let kernels = std::env::temp_dir().join(format!("glm53f-norm-runtime-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&kernels);
        let norm = kernels.join("glm53f/norm");
        std::fs::create_dir_all(&norm).unwrap();
        assert_eq!(
            cute_runtime_directory(&norm),
            kernels.join("runtime/cutlass-dsl/nvidia_cutlass_dsl/cu13/lib")
        );
        std::fs::write(norm.join(CUTE_RUNTIME), b"elf").unwrap();
        assert_eq!(cute_runtime_directory(&norm), norm);
        std::fs::remove_dir_all(&kernels).unwrap();
    }
}
