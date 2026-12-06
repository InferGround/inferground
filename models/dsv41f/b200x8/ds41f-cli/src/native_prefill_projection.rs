//! Host binding for the pinned DeepInfer merged prefill projection.
//!
//! The complete path remains gated on the original FP32-to-BF16 index cast.
//! Loading this module alone does not establish full device-path admission.
#![allow(dead_code)]

use crate::{
    cudamem,
    layer0::{last_error, Buffer},
};
use ds41f_sys::abi::{dtype, status, Tensor};
use serde_json::{json, Value};
use std::{ffi::c_void, path::Path, ptr::NonNull};

const ROWS: usize = 1024;
const HIDDEN: usize = 5120;
const PARTS: [usize; 3] = [512, 512, 32];
const WIDTH: usize = 1056;
const CUBIN_SHA: &str = "cfd799587540126e27a6f5b81bd725a4fd8a5629162dfbc448fef4f4586a2015";
const SOURCE_SHA: &str = "05e386a1d59dab8ae905739ed41d578df69abb6dd7ce8914c06380468fad31c5";
const CACHE_KEY: &str = "8c3374387e52eedc3c6b82e496966a54";

extern "C" {
    fn d41f_original_dg_profile_active() -> u32;
    fn d41f_mla_original_owner(
        prefill: *mut u64, decode: *mut u64, sparse_without_lengths: *mut u64,
    ) -> *const std::ffi::c_char;
    fn d41f_original_current_hidden_projection(
        a: *const Tensor,
        b: *const Tensor,
        d: *mut Tensor,
        stream: *mut c_void,
    ) -> i32;
    fn d41f_gemm_nt_bf16(
        a: *const Tensor,
        b: *const Tensor,
        d: *mut Tensor,
        stream: *mut c_void,
    ) -> i32;
    fn d41f_native_prefill_projection_load(cubin: *const c_void, owner: *mut *mut c_void) -> i32;
    fn d41f_native_prefill_projection_launch(
        owner: *const c_void,
        a: *const Tensor,
        b: *const Tensor,
        d: *mut Tensor,
        stream: *mut c_void,
    ) -> i32;
    fn d41f_native_prefill_projection_destroy(owner: *mut c_void);
}

/// Observe the runtime settings and the actual dynamically mapped Torch owners.
pub(crate) fn runtime_profile_report() -> Value {
    // SAFETY: the getter has no pointer arguments and checks initialization first.
    let active = unsafe { d41f_original_dg_profile_active() } == 1;
    let mut libraries = std::collections::BTreeSet::new();
    if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
        for line in maps.lines() {
            let Some(start) = line.find('/') else {
                continue;
            };
            let path = &line[start..];
            let name = Path::new(path)
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("");
            if ["libtorch", "libc10", "libcudart", "libnccl"]
                .iter()
                .any(|prefix| name.starts_with(prefix))
            {
                libraries.insert(path.to_owned());
            }
        }
    }
    let mut prefill = 0;
    let mut decode = 0;
    let mut sparse_without_lengths = 0;
    // SAFETY: all counters are live. The returned path belongs to the process
    // loader for the lifetime of the linked original FlashMLA library.
    let flashmla_path = unsafe {
        d41f_mla_original_owner(&mut prefill, &mut decode, &mut sparse_without_lengths)
    };
    let flashmla = (!flashmla_path.is_null()).then(|| {
        let path = unsafe { std::ffi::CStr::from_ptr(flashmla_path) }.to_string_lossy();
        json!({
            "path": path, "prefill_host_enqueues": prefill, "decode_host_enqueues": decode,
            "sparse_decode_without_extra_lengths": sparse_without_lengths,
        })
    });
    json!({
        "original_flashmla": flashmla,
        "requested": std::env::var("DS41F_R10_ORIGINAL_DG_PROFILE").as_deref() == Ok("1"),
        "active": active,
        "mk_alignment": if active { Some(256) } else { None },
        "pdl": if active { Some(true) } else { None },
        "bf16_compiled_dims": if active { Some("nk") } else { None },
        "mapped_libraries": libraries,
        "full_device_admission": false,
        "scope": "runtime_settings_and_loaded_libraries_only",
    })
}

/// Original merge_linear_weights order, performed once while loading parameters.
pub(crate) fn merge_checkpoint_rows(parts: [&[u8]; 3]) -> Result<Vec<u8>, String> {
    for (part, rows) in parts.iter().zip(PARTS) {
        if part.len() != rows * HIDDEN * 2 {
            return Err("Original merged projection weight has the wrong BF16 byte span".into());
        }
    }
    let mut merged = Vec::with_capacity(WIDTH * HIDDEN * 2);
    for part in parts {
        merged.extend_from_slice(part);
    }
    Ok(merged)
}

fn validate_geometry(input: &Buffer, weight: &Buffer, output: &Buffer) -> Result<(), String> {
    for (buffer, shape, dt) in [
        (input, [ROWS, HIDDEN], dtype::BF16),
        (weight, [WIDTH, HIDDEN], dtype::BF16),
        (output, [ROWS, WIDTH], dtype::F32),
    ] {
        if buffer.shape != shape || buffer.dtype != dt || !buffer.is_contiguous() {
            return Err(
                "Original merged projection requires dense M1024 N1056 K5120 BF16 to FP32".into(),
            );
        }
    }
    Ok(())
}

/// Retains the FP32 owner through all consumers of its strided column views.
pub(crate) struct ProjectionOutput {
    storage: Buffer,
}

impl ProjectionOutput {
    pub(crate) fn new(storage: Buffer) -> Result<Self, String> {
        if storage.shape.len() != 2
            || !FORWARD_ROWS.contains(&storage.shape[0])
            || storage.shape[1] != WIDTH
            || storage.dtype != dtype::F32
            || !storage.is_contiguous()
        {
            return Err("Original merged projection output must be dense FP32 [1024,1056]".into());
        }
        Ok(Self { storage })
    }

    /// A view borrows this output. Keep this owner through the consumer launch.
    pub(crate) fn part(&self, index: usize) -> Result<Buffer, String> {
        let width = *PARTS
            .get(index)
            .ok_or("Unknown original merged projection part")?;
        let column: usize = PARTS[..index].iter().sum();
        Ok(Buffer::reinterpreted_at(
            &self.storage,
            column * size_of::<f32>(),
            &[self.storage.shape[0], width],
            &[WIDTH as i64, 1],
        ))
    }
}

pub(crate) struct NativePrefillProjection {
    owner: NonNull<c_void>,
    host_enqueues: u64,
    capture_enqueues: u64,
}

impl NativePrefillProjection {
    pub(crate) fn load(directory: &Path) -> Result<Self, String> {
        if !cudamem::device_mode() || ds41f_shim::stream::legacy_build() {
            return Err(
                "Original merged projection requires the explicit-stream device backend".into(),
            );
        }
        let cubin = std::fs::read(directory.join("kernel.cubin"))
            .map_err(|error| format!("Original merged projection cubin: {error}"))?;
        let source = std::fs::read(directory.join("kernel.cu"))
            .map_err(|error| format!("Original merged projection source: {error}"))?;
        if cubin.len() != 43496
            || crate::tapio::sha256_hex(&cubin) != CUBIN_SHA
            || crate::tapio::sha256_hex(&source) != SOURCE_SHA
        {
            return Err("Original merged projection artifact fingerprint differs".into());
        }
        let mut raw = std::ptr::null_mut();
        // SAFETY: CUDA loads the verified image synchronously and raw is writable.
        let code = unsafe { d41f_native_prefill_projection_load(cubin.as_ptr().cast(), &mut raw) };
        if code != status::OK {
            return Err(format!("Original merged projection load: {}", last_error()));
        }
        Ok(Self {
            owner: NonNull::new(raw).ok_or("Original merged projection returned no owner")?,
            host_enqueues: 0,
            capture_enqueues: 0,
        })
    }

    pub(crate) fn launch(
        &mut self,
        input: &Buffer,
        weight: &Buffer,
    ) -> Result<ProjectionOutput, String> {
        let output = Buffer::overwritten(&[ROWS, WIDTH], dtype::F32);
        validate_geometry(input, weight, &output)?;
        if !input.is_device() || !weight.is_device() || !output.is_device() {
            return Err("Original merged projection requires device storage".into());
        }
        let stream = ds41f_shim::stream::entry("d41f_native_prefill_projection_launch")?;
        if stream.is_null() || stream != cudamem::copy_stream() {
            return Err("Original merged projection requires the installed model stream".into());
        }
        // SAFETY: the owner and all descriptors remain live through this launch.
        let code = unsafe {
            d41f_native_prefill_projection_launch(
                self.owner.as_ptr(),
                input.ptr(),
                weight.ptr(),
                output.out_ptr(),
                stream,
            )
        };
        if code != status::OK {
            return Err(format!(
                "Original merged projection launch: {}",
                last_error()
            ));
        }
        self.host_enqueues += 1;
        self.capture_enqueues += u64::from(cudamem::capture_active());
        ProjectionOutput::new(output)
    }

    pub(crate) fn report(&self) -> Value {
        json!({
            "cache_key": CACHE_KEY, "cubin_sha256": CUBIN_SHA, "source_sha256": SOURCE_SHA,
            "geometry": [ROWS, WIDTH, HIDDEN], "pdl": true,
            "host_enqueues": self.host_enqueues, "capture_enqueues": self.capture_enqueues,
            "full_path_admitted": false, "pending": "original_index_cast_and_forward_integration",
        })
    }
}

impl Drop for NativePrefillProjection {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner of the loaded CUDA library handle.
        unsafe { d41f_native_prefill_projection_destroy(self.owner.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merged_checkpoint_preserves_gate_latent_index_order() {
        let gate = vec![0x21; PARTS[0] * HIDDEN * 2];
        let latent = vec![0x46; PARTS[1] * HIDDEN * 2];
        let index = vec![0x9a; PARTS[2] * HIDDEN * 2];
        let merged = merge_checkpoint_rows([&gate, &latent, &index]).unwrap();
        assert_eq!(&merged[..gate.len()], gate.as_slice());
        assert_eq!(
            &merged[gate.len()..gate.len() + latent.len()],
            latent.as_slice()
        );
        assert_eq!(&merged[gate.len() + latent.len()..], index.as_slice());
        assert!(merge_checkpoint_rows([&gate[2..], &latent, &index]).is_err());
        assert!(merge_checkpoint_rows([&index, &latent, &gate]).is_err());
    }

    #[test]
    fn split_views_preserve_original_physical_row_pitch() {
        crate::layer0::with_host_only(|| {
            let bytes: Vec<u8> = (0..ROWS * WIDTH)
                .flat_map(|i| (i as f32).to_le_bytes())
                .collect();
            let output =
                ProjectionOutput::new(Buffer::from_bytes(&[ROWS, WIDTH], dtype::F32, bytes))
                    .unwrap();
            for (index, column) in [0, 512, 1024].into_iter().enumerate() {
                let part = output.part(index).unwrap();
                assert_eq!(part.shape, [ROWS, PARTS[index]]);
                assert_eq!(part.bytes_len(), ((ROWS - 1) * WIDTH + PARTS[index]) * 4);
                let dense = part.read_dense().unwrap();
                assert_eq!(dense.len(), ROWS * PARTS[index] * 4);
                for row in [0, 1, ROWS - 1] {
                    for col in [0, PARTS[index] - 1] {
                        let offset = (row * PARTS[index] + col) * 4;
                        let actual =
                            f32::from_le_bytes(dense[offset..offset + 4].try_into().unwrap());
                        assert_eq!(actual, (row * WIDTH + column + col) as f32);
                    }
                }
            }
            assert!(output.part(3).is_err());
            assert!(ProjectionOutput::new(Buffer::host(&[ROWS, WIDTH], dtype::BF16)).is_err());
        });
    }

    #[test]
    fn rejects_unproved_projection_shapes_and_strides() {
        crate::layer0::with_host_only(|| {
            let a = Buffer::host(&[ROWS, HIDDEN], dtype::BF16);
            let b = Buffer::host(&[WIDTH, HIDDEN], dtype::BF16);
            let d = Buffer::host(&[ROWS, WIDTH], dtype::F32);
            validate_geometry(&a, &b, &d).unwrap();
            let short = Buffer::host(&[512, HIDDEN], dtype::BF16);
            assert!(validate_geometry(&short, &b, &d).is_err());
            let transposed = Buffer::reinterpreted(&b, &[WIDTH, HIDDEN], &[1, WIDTH as i64]);
            assert!(validate_geometry(&a, &transposed, &d).is_err());
        });
    }
}

pub(crate) const R2_SOURCE_LAYERS: [usize; 3] = [2, 8, 14];
pub(crate) const INDEX_SOURCE_LAYERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
const FORWARD_ROWS: [usize; 7] = [1, 8, 16, 32, 128, 512, 1024];

pub(crate) fn requested() -> bool {
    std::env::var("DS41F_R10_ORIGINAL_CURRENT_HIDDEN").as_deref() == Ok("1")
}

pub(crate) fn weight_bytes(layers: usize) -> u64 {
    if requested() {
        (R2_SOURCE_LAYERS
            .iter()
            .filter(|&&layer| layer < layers)
            .count()
            * WIDTH
            * HIDDEN
            * 2) as u64
    } else {
        0
    }
}

static MERGED_ENQUEUES: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];
static MERGED_CAPTURE_ENQUEUES: [std::sync::atomic::AtomicU64; 7] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 7];
static INDEX_ENQUEUES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SHARED_KV_ENQUEUES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn current_hidden_report() -> Value {
    use std::sync::atomic::Ordering;
    let shapes: Vec<_> = FORWARD_ROWS
        .iter()
        .enumerate()
        .map(|(i, &rows)| {
            json!({
                "rows": rows, "merged_host_enqueues": MERGED_ENQUEUES[i].load(Ordering::Relaxed),
                "merged_capture_enqueues": MERGED_CAPTURE_ENQUEUES[i].load(Ordering::Relaxed),
            })
        })
        .collect();
    json!({
        "enabled": requested(), "merged_layers": R2_SOURCE_LAYERS,
        "index_source_layers": INDEX_SOURCE_LAYERS, "per_shape": shapes,
        "separate_bf16_index_enqueues": INDEX_ENQUEUES.load(Ordering::Relaxed),
        "shared_hidden_kv_enqueues": SHARED_KV_ENQUEUES.load(Ordering::Relaxed),
        "compiled_dims": "nk", "reference_output_order": ["gate", "latent", "index_weights"],
    })
}

fn original_bf16_projection(
    input: &Buffer,
    weight: &Buffer,
    width: usize,
    fp32: bool,
) -> Result<Buffer, String> {
    let rows = input
        .shape
        .first()
        .copied()
        .ok_or("Missing current-hidden projection rows")?;
    if !FORWARD_ROWS.contains(&rows)
        || input.shape != [rows, HIDDEN]
        || input.dtype != dtype::BF16
        || weight.shape != [width, HIDDEN]
        || weight.dtype != dtype::BF16
        || !input.is_contiguous()
        || !weight.is_contiguous()
        || !input.is_device()
        || !weight.is_device()
    {
        return Err("Original current-hidden projection received an unproved input layout".into());
    }
    // SAFETY: the query has no pointer arguments and checks initialization.
    if unsafe { d41f_original_dg_profile_active() } != 1 {
        return Err(
            "Original current-hidden projection requires original DeepGEMM initialization".into(),
        );
    }
    let out = allocate_current_hidden(rows, width, fp32)?;
    let stream = ds41f_shim::stream::entry("d41f_original_current_hidden_projection")?;
    if stream.is_null() || stream != cudamem::copy_stream() {
        return Err(
            "Original current-hidden projection requires the installed model stream".into(),
        );
    }
    // SAFETY: all tensor descriptors retain their buffers through the original call.
    let code = unsafe {
        if fp32 {
            d41f_original_current_hidden_projection(
                input.ptr(),
                weight.ptr(),
                out.out_ptr(),
                stream,
            )
        } else {
            d41f_gemm_nt_bf16(input.ptr(), weight.ptr(), out.out_ptr(), stream)
        }
    };
    if code != status::OK {
        return Err(format!(
            "Original current-hidden projection: {}",
            last_error()
        ));
    }
    Ok(out)
}

fn allocate_current_hidden(rows: usize, width: usize, fp32: bool) -> Result<Buffer, String> {
    // CUDA graph nodes must retain these raw Rust allocations after the
    // layer drops its CurrentHiddenProjection. Use one slot per shape.
    let scope = match (width, fp32) {
        (WIDTH, true) => "original_c2_projection",
        (32, false) => "original_index_weight_projection",
        (512, false) => "original_shared_kv_projection",
        _ => return Err("Unexpected original current-hidden output shape".into()),
    };
    let _slot = (crate::allocpool::graph_workspace() != 0)
        .then(|| crate::allocpool::enter_step(scope));
    Ok(Buffer::overwritten(&[rows, width], if fp32 { dtype::F32 } else { dtype::BF16 }))
}

/// Lives from the original pre-Q projection boundary through index selection.
pub(crate) struct CurrentHiddenProjection {
    merged: Option<ProjectionOutput>,
    cast: Option<crate::native_index_weight_cast::OriginalIndexWeightCast>,
    index: Option<Buffer>,
    shared_kv: Option<Buffer>,
}

impl CurrentHiddenProjection {
    pub(crate) fn prepare(
        geo: &crate::layer0::Geo,
        weights: &mut crate::layer0::Weights,
        scratch: &crate::layer0::Scratch,
        rows: usize,
    ) -> Result<Option<Self>, String> {
        let layer = weights.layer();
        if !requested() || !INDEX_SOURCE_LAYERS.contains(&layer) {
            return Ok(None);
        }
        if geo.hidden != HIDDEN || !FORWARD_ROWS.contains(&rows) {
            return Err(
                "Original current-hidden projection requires the fixed DSV41F geometry".into(),
            );
        }
        let input = crate::layer0::scratch_get(scratch, "attn_normed")?;
        if input.shape != [rows, HIDDEN] {
            return Err(
                "Original current-hidden projection requires the current normalized hidden".into(),
            );
        }
        use std::sync::atomic::Ordering;
        if R2_SOURCE_LAYERS.contains(&layer) {
            let weight = weights.resident_original_current_hidden()?;
            let output =
                ProjectionOutput::new(original_bf16_projection(input, &weight, WIDTH, true)?)?;
            let cast =
                crate::native_index_weight_cast::OriginalIndexWeightCast::new(&output.part(2)?)?;
            let i = FORWARD_ROWS.iter().position(|&n| n == rows).unwrap();
            MERGED_ENQUEUES[i].fetch_add(1, Ordering::Relaxed);
            MERGED_CAPTURE_ENQUEUES[i]
                .fetch_add(u64::from(cudamem::capture_active()), Ordering::Relaxed);
            Ok(Some(Self {
                merged: Some(output),
                cast: Some(cast),
                index: None,
                shared_kv: None,
            }))
        } else {
            let weight = weights
                .resident_tensor(
                    "layers.0.attn.indexer.weights_proj.weight",
                    &[32, HIDDEN],
                    dtype::BF16,
                )?
                .ok_or("Original index projection requires resident checkpoint weights")?;
            let index = original_bf16_projection(input, &weight, 32, false)?;
            INDEX_ENQUEUES.fetch_add(1, Ordering::Relaxed);
            let shared_kv = if layer == 20 {
                // At the first YOCO source, _resolve_shared_hidden returns this
                // current normalized input. Later layers only reuse its KV pages.
                let weight = weights
                    .resident_tensor(
                        "layers.0.attn.compressor.wkv.weight",
                        &[512, HIDDEN],
                        dtype::BF16,
                    )?
                    .ok_or("Original YOCO projection requires resident checkpoint weights")?;
                let output = original_bf16_projection(input, &weight, 512, false)?;
                SHARED_KV_ENQUEUES.fetch_add(1, Ordering::Relaxed);
                Some(output)
            } else {
                None
            };
            Ok(Some(Self {
                merged: None,
                cast: None,
                index: Some(index),
                shared_kv,
            }))
        }
    }

    pub(crate) fn compressor_parts(&self) -> Result<(Buffer, Buffer), String> {
        let output = self
            .merged
            .as_ref()
            .ok_or("Original ratio-2 projection is missing")?;
        Ok((output.part(0)?, output.part(1)?))
    }

    pub(crate) fn shared_kv(&self) -> Result<Buffer, String> {
        self.shared_kv
            .as_ref()
            .map(Buffer::borrowed)
            .ok_or("Original YOCO projection is missing".into())
    }

    pub(crate) fn index_weights_view(&self) -> Result<Buffer, String> {
        let source = self.index_weights()?;
        Ok(Buffer::reinterpreted(
            source,
            &source.shape,
            &source.tensor.stride[..source.shape.len()],
        ))
    }

    pub(crate) fn index_weights(&self) -> Result<&Buffer, String> {
        if let Some(cast) = &self.cast {
            Ok(cast.buffer())
        } else {
            self.index
                .as_ref()
                .ok_or("Original index projection is missing".into())
        }
    }
}

/// Move compressor submission to the original post-Q boundary in production.
pub(crate) fn ordered_attention_steps(
    mut steps: Vec<&'static crate::layer0::Step>,
) -> Result<Vec<&'static crate::layer0::Step>, String> {
    if requested() {
        reorder_compressor(&mut steps)?;
    }
    Ok(steps)
}

fn reorder_compressor(steps: &mut Vec<&'static crate::layer0::Step>) -> Result<(), String> {
    let Some(position) = steps
        .iter()
        .position(|s| matches!(s.id, "c1_compress_kv" | "c1b_compress_kv_ratio1"))
    else {
        return Ok(());
    };
    let compressor = steps.remove(position);
    let index = steps
        .iter()
        .position(|s| s.id == "i1_indexer_qk_pack")
        .ok_or("Original compressor source requires the local index branch")?;
    if !steps[..index].iter().any(|s| s.id == "s10_q_b_proj") {
        return Err("Original compressor must follow the Q-B projection".into());
    }
    steps.insert(index, compressor);
    Ok(())
}

#[cfg(test)]
mod original_forward_order_tests {
    use super::*;
    #[test]
    fn compressor_follows_qb_before_index_and_preserves_other_steps() {
        let find = |name| {
            crate::layer0::STEPS
                .iter()
                .find(|step| step.id == name)
                .unwrap()
        };
        for compressor in ["c1_compress_kv", "c1b_compress_kv_ratio1"] {
            let mut steps: Vec<_> = [
                "s3_attn_norm",
                compressor,
                "s5_q_a_kv_proj",
                "s7_kv_norm_rope",
                "s10_q_b_proj",
                "i1_indexer_qk_pack",
                "i2_indexer_select",
            ]
            .into_iter()
            .map(find)
            .collect();
            reorder_compressor(&mut steps).unwrap();
            assert_eq!(
                steps.iter().map(|step| step.id).collect::<Vec<_>>(),
                [
                    "s3_attn_norm",
                    "s5_q_a_kv_proj",
                    "s7_kv_norm_rope",
                    "s10_q_b_proj",
                    compressor,
                    "i1_indexer_qk_pack",
                    "i2_indexer_select"
                ]
            );
        }
        let mut absent_index = vec![find("c1_compress_kv"), find("s10_q_b_proj")];
        assert!(reorder_compressor(&mut absent_index).is_err());
    }

    #[test]
    fn original_projection_graph_slots_survive_drop_and_stay_disjoint() {
        let _device = crate::cudamem::fake::enter_device();
        let _pool = crate::allocpool::test_lock();
        crate::allocpool::set_test_slots(Some(true));
        let handout = || {
            [(WIDTH, true), (32, false), (512, false)].map(|(width, fp32)| {
                allocate_current_hidden(8, width, fp32).unwrap().address()
            })
        };
        let real = crate::allocpool::in_graph_workspace(31, handout);
        let identity = crate::allocpool::in_graph_workspace(31, crate::allocpool::graph_slot_identity);
        let idle = crate::allocpool::in_graph_workspace(32, handout);
        assert_eq!(identity.len(), 3);
        assert_eq!(real.into_iter().collect::<std::collections::BTreeSet<_>>().len(), 3);
        assert!(real.iter().all(|pointer| !idle.contains(pointer)));
        assert_eq!(real, crate::allocpool::in_graph_workspace(31, handout));
        assert_eq!(idle, crate::allocpool::in_graph_workspace(32, handout));
        assert_eq!(identity, crate::allocpool::in_graph_workspace(31, crate::allocpool::graph_slot_identity));
        assert!(allocate_current_hidden(8, WIDTH, false).is_err());
        crate::allocpool::reset_slots();
        crate::allocpool::set_test_slots(Some(false));
        crate::allocpool::set_test_pool(None);
        crate::allocpool::set_test_census(Some(false));
    }

    #[test]
    fn original_split_preserves_pitch_for_every_forward_shape() {
        crate::layer0::with_host_only(|| {
            for rows in FORWARD_ROWS {
                let output =
                    ProjectionOutput::new(Buffer::host(&[rows, WIDTH], dtype::F32)).unwrap();
                for (index, column) in [0, 512, 1024].into_iter().enumerate() {
                    let part = output.part(index).unwrap();
                    assert_eq!(part.shape, [rows, PARTS[index]]);
                    assert_eq!(part.tensor.stride[..2], [WIDTH as i64, 1]);
                    assert_eq!(part.address() - output.storage.address(), column * 4);
                    assert_eq!(part.bytes_len(), ((rows - 1) * WIDTH + PARTS[index]) * 4);
                }
            }
            for rows in [0, 2, 64, 1025] {
                assert!(ProjectionOutput::new(Buffer::host(&[rows, WIDTH], dtype::F32)).is_err());
            }
        });
    }
}
