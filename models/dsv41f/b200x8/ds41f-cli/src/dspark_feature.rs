//! The main model's DSpark feature hook, behind `DS41F_R11_DSPARK_DRAFT=1`.
//!
//! DeepInfer writes the DFlash draft layers' main-token keys from inside the main model
//! forward (`decoder_layer.py:92-95,144-145`, `deepseek.py:172-223`, `mtp/dflash.py:198-229`):
//!
//! * H1, target layers 37/38/39 (`dspark_target_layer_ids`): the attention-input HC trunk
//!   `[n, 4, 5120]` (`residual.residual` after `attn_norm_forward`, the Rust scratch
//!   `trunk_attn`) is reduced by `dflash_input_store_tl(5120, 4)` into column block `i` of
//!   `dflash_input [n, 15360]`.
//! * H2: `projection(dflash_input)`: `tile_kernels.per_token_cast` (e4m3, 32, round, packed
//!   ue8m0, TMA column-major) and the fp8 GEMM with `mtp.0.main_proj`.
//! * H3: `projection_norm` (`mtp.0.main_norm`, eps 1e-20, fp8 out with the same cast
//!   parameters), then `main_kv_proj`, the rows of `mtp.{0,1,2}.attn.wkv`.
//! * H4: per draft layer `i`, `fused_norm_rope_hadamard_cast_store_kvcache` of
//!   `main_k[:, i]` with `mtp.i.attn.kv_norm`, the DFlash layer's plain RoPE and the main
//!   model's `slot_mapping_store_swa`.
//!
//! Device code is DeepInfer's only: the two pinned TileLang cubins below, DeepInfer's
//! `norm_tl` instance through `d41f_norm`, DeepGEMM through `fp8_block_gemm`, and the pinned
//! ring-134 SWA store through [`NativeDecodeKv::store_swa_rows`].

use super::*;
use crate::decode40::decode_native_kv::{args, Handle, Module, NativeDecodeKv};
use ds41f_weights::safetensors::DType;
use core::ffi::c_void;
use std::ptr::{from_mut, null, null_mut};

/// `text_config.dspark_target_layer_ids` of the pinned checkpoint.
pub(super) const TARGET_LAYERS: [usize; FEATURE_LAYERS] = [37, 38, 39];
/// Draft layers, one feature slice each.
pub(super) const FEATURE_LAYERS: usize = 3;
const HIDDEN: usize = 5120;
const HC_MULT: usize = 4;
/// `hidden_size * len(dspark_target_layer_ids)`.
const INPUT: usize = HIDDEN * FEATURE_LAYERS;
/// `MTP_num_layers * qk_head_dim`.
const MAIN_KV: usize = KV_HEAD_DIM * FEATURE_LAYERS;
const SF_GROUP: usize = 32;
const SF_WORD: usize = 4 * SF_GROUP;

const INPUT_STORE_ENV: &str = "DS41F_R11_NATIVE_DFLASH_INPUT_STORE_DIR";
const INPUT_STORE_SHA: &str = "54a8f7991b23fcb1d4de51f043af8aef57c1394ebd9eeca1875d11911008d7fe";
const CAST_ENV: &str = "DS41F_R11_NATIVE_CAST_15360_DIR";
const CAST_SHA: &str = "4cbfebb47c46ca65fa7f80bc5de85bd1a18312a6f25bfaf4dc06e6632d0029fc";
/// `per_token_cast_impl`'s `SMALL_BATCH_THRESHOLD`: the pinned instance is the small-batch one.
const CAST_SMALL_BATCH_ROWS: usize = 4096;
/// DeepInfer's large-batch `per_token_cast` instance (32 threads x 64 elements, the same
/// grid), harvested from its TileLang cache after the GSM8K run compiled it.
const CAST_LARGE_ENV: &str = "DS41F_R11_NATIVE_CAST_15360_LARGE_DIR";
const CAST_LARGE_SHA: &str = "fcd08ada4ecec354bc3196ef00c11ad6412532deba6089e149a4ece58b2d9058";
const CHECK_ENV: &str = "DS41F_R11_DSPARK_FEATURE_CHECK";

extern "C" {
    fn d41f_norm(
        x: *const Tensor,
        y: *mut Tensor,
        w: *const Tensor,
        residual: *const Tensor,
        residual_out: *mut Tensor,
        sf: *mut Tensor,
        shared_sf: *mut Tensor,
        y_origin: *mut Tensor,
        args: *const layer0::NormArgs,
        stream: *mut c_void,
    ) -> i32;
    fn d41f_dflash_input_store_ref(
        x: *const Tensor,
        out: *mut Tensor,
        n_embed: i32,
        hc_mult: i32,
        stream: *mut c_void,
    ) -> i32;
}

/// Position of `layer` in `dspark_target_layer_ids`.
pub(super) fn target_index(layer: usize) -> Option<usize> {
    TARGET_LAYERS.iter().position(|&target| target == layer)
}

fn check_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(CHECK_ENV).as_deref() == Ok("1"))
}

/// Eager forwards checked per process: the check synchronizes, so it covers the first
/// prefill dispatches and the decode warm walks rather than the whole run.
const CHECK_LIMIT: usize = 24;

fn check_due() -> bool {
    static SEEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    check_enabled() && !crate::cudamem::capture_active()
        && SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < CHECK_LIMIT
}

/// The first and the last row of a dispatch (the last rows are the ones the rings keep).
fn checked_rows(rows: usize) -> Vec<usize> {
    if rows > 1 { vec![0, rows - 1] } else { vec![0] }
}

/// TileLang's launch of `_dflash_input_store_kernel` (host_kernel.cu of 8c95e6ee):
/// grid `(n, 5120 / 1024)`, 128 threads, no dynamic shared memory.
fn input_store_grid(rows: usize) -> [u32; 3] {
    [rows as u32, (HIDDEN / 1024) as u32, 1]
}

/// TileLang's launch of `per_token_cast_kernel_kernel` (host_kernel.cu of b34d6b7e):
/// `((num_tokens + 1) >> 1) * 15` CTAs of 64 threads, two tokens by 1024 columns each.
fn cast_grid(rows: usize) -> [u32; 3] {
    [(rows.div_ceil(2) * (INPUT / 1024)) as u32, 1, 1]
}

/// Words of one row's packed ue8m0 scales, and the MN-major word stride DeepGEMM's packed
/// `sfa` takes (`alloc_scaling_factors` with `use_tma_aligned_col_major_sf`: 16-byte rows).
fn sf_word_stride(rows: usize) -> usize {
    layer0::align_up(rows, 4)
}

/// `merge_linear_weights([mtp.i.attn.wkv for i in 0..3])` (`dflash.py:116-123`): the
/// three `[512, 5120]` fp8 weights and their `[16, 160]` ue8m0 block scales concatenated on
/// the output rows, in draft-layer order, with the scales decoded to the f32 block table the
/// GEMM's `sfb` takes.
fn merge_main_kv_rows(weights: [&[u8]; FEATURE_LAYERS], scales: [&[u8]; FEATURE_LAYERS])
    -> Result<(Vec<u8>, Vec<f32>), String>
{
    let rows = KV_HEAD_DIM;
    let k = HIDDEN;
    let sf_rows = rows / SF_GROUP;
    let sf_cols = k / SF_GROUP;
    let mut weight = Vec::with_capacity(MAIN_KV * k);
    let mut scale = Vec::with_capacity(MAIN_KV / SF_GROUP * sf_cols);
    for (layer, (w, s)) in weights.iter().zip(scales).enumerate() {
        if w.len() != rows * k || s.len() != sf_rows * sf_cols {
            return Err(format!(
                "main_kv_proj part {layer}: {} weight / {} scale bytes, expected {} / {}",
                w.len(), s.len(), rows * k, sf_rows * sf_cols
            ));
        }
        weight.extend_from_slice(w);
        scale.extend(layer0::ue8m0_bytes_to_f32(s));
    }
    Ok((weight, scale))
}

/// The hook's run-lifetime device state: the pinned kernels, the five weights it reads and
/// the activations it writes, all at the engine's row capacity so every address is fixed
/// before a decode graph captures it. One instance per rank thread, never freed (the
/// same lifetime as [`Buffer::persistent_buffer`]).
pub(super) struct DsparkFeature {
    store_module: Module,
    store_fn: Handle,
    cast_module: Module,
    cast_fn: Handle,
    /// The large-batch instance for rows above 4096, when its directory is set.
    cast_large: Option<(Module, Handle)>,
    capacity: usize,
    main_proj: Buffer,
    main_proj_sf: Buffer,
    main_norm: Buffer,
    main_kv: Buffer,
    main_kv_sf: Buffer,
    kv_norm: [Buffer; FEATURE_LAYERS],
    dflash_input: Buffer,
    cast: Buffer,
    cast_sf: Buffer,
    projected: Buffer,
    normed: Buffer,
    normed_sf: Buffer,
    main_k: Buffer,
}

thread_local! {
    static SHARED: std::cell::Cell<Option<&'static DsparkFeature>> = const { std::cell::Cell::new(None) };
}

/// The rank's feature state, built on first use outside any capture.
pub(super) fn shared(weights: &mut Weights) -> Result<&'static DsparkFeature, String> {
    if let Some(feature) = SHARED.with(std::cell::Cell::get) {
        return Ok(feature);
    }
    if !crate::cudamem::device_mode() || crate::cudamem::capture_active() {
        return Err("DSpark feature state must be built on the device before any capture".into());
    }
    let feature = crate::allocpool::in_graph_workspace(0, || {
        crate::allocpool::outside_slots(|| DsparkFeature::load(weights))
    })?;
    let feature: &'static DsparkFeature = Box::leak(Box::new(feature));
    SHARED.with(|cell| cell.set(Some(feature)));
    eprintln!(
        "DS41F_R11_DSPARK_FEATURE_READY rows={} input_store_sha={} cast_sha={} main_kv_rows={MAIN_KV}",
        feature.capacity, &INPUT_STORE_SHA[..12], &CAST_SHA[..12],
    );
    Ok(feature)
}

fn checkpoint(weights: &mut Weights, name: &str, dtype: DType, shape: &[usize]) -> Result<layer0::RawTensor, String> {
    let tensor = weights.get(name)?;
    if tensor.dtype != dtype || tensor.shape != shape {
        return Err(format!("{name} is {:?} {:?}, the DSpark hook needs {dtype:?} {shape:?}", tensor.dtype, tensor.shape));
    }
    Ok(tensor)
}

impl DsparkFeature {
    fn load(weights: &mut Weights) -> Result<Self, String> {
        let store_module = Module::load(INPUT_STORE_ENV, INPUT_STORE_SHA)?;
        let store_fn = store_module.function(c"_dflash_input_store_kernel")?;
        let cast_module = Module::load(CAST_ENV, CAST_SHA)?;
        let cast_fn = cast_module.function(c"per_token_cast_kernel_kernel")?;
        let cast_large = match std::env::var_os(CAST_LARGE_ENV) {
            Some(_) => {
                let module = Module::load(CAST_LARGE_ENV, CAST_LARGE_SHA)?;
                let function = module.function(c"per_token_cast_kernel_kernel")?;
                Some((module, function))
            }
            None => None,
        };

        let proj = checkpoint(weights, "mtp.0.main_proj.weight", DType::F8E4M3, &[HIDDEN, INPUT])?;
        let proj_scale = checkpoint(weights, "mtp.0.main_proj.scale", DType::F8E8M0,
            &[HIDDEN / SF_GROUP, INPUT / SF_GROUP])?;
        let norm = checkpoint(weights, "mtp.0.main_norm.weight", DType::Bf16, &[HIDDEN])?;
        let mut wkv = Vec::with_capacity(FEATURE_LAYERS);
        let mut wkv_scale = Vec::with_capacity(FEATURE_LAYERS);
        let mut kv_norm = Vec::with_capacity(FEATURE_LAYERS);
        for layer in 0..FEATURE_LAYERS {
            wkv.push(checkpoint(weights, &format!("mtp.{layer}.attn.wkv.weight"), DType::F8E4M3,
                &[KV_HEAD_DIM, HIDDEN])?);
            wkv_scale.push(checkpoint(weights, &format!("mtp.{layer}.attn.wkv.scale"), DType::F8E8M0,
                &[KV_HEAD_DIM / SF_GROUP, HIDDEN / SF_GROUP])?);
            let weight = checkpoint(weights, &format!("mtp.{layer}.attn.kv_norm.weight"), DType::Bf16,
                &[KV_HEAD_DIM])?;
            kv_norm.push(Buffer::from_bytes(&[KV_HEAD_DIM], dtype::BF16, weight.bytes.as_slice()));
        }
        let (main_kv, main_kv_scale) = merge_main_kv_rows(
            std::array::from_fn(|layer| wkv[layer].bytes.as_slice()),
            std::array::from_fn(|layer| wkv_scale[layer].bytes.as_slice()),
        )?;
        // A packed tail dispatch stores up to (budget / prompt) x 144 rows, at most 32
        // slots x 144 = 4608 (short variable-length prompts); the cast runs per 4096-row
        // chunk.
        let capacity = layer0::r11_prefill_capacity().min(2 * CAST_SMALL_BATCH_ROWS);
        let words = sf_word_stride(capacity);
        Ok(Self {
            store_module,
            store_fn,
            cast_module,
            cast_fn,
            cast_large,
            capacity,
            main_proj: Buffer::from_bytes(&[HIDDEN, INPUT], dtype::FP8_E4M3, proj.bytes.as_slice()),
            main_proj_sf: Buffer::from_bytes(&layer0::weight_sf_shape(HIDDEN, INPUT), dtype::F32,
                layer0::f32_bytes(&layer0::ue8m0_bytes_to_f32(proj_scale.bytes.as_slice()))),
            main_norm: Buffer::from_bytes(&[HIDDEN], dtype::BF16, norm.bytes.as_slice()),
            main_kv: Buffer::from_bytes(&[MAIN_KV, HIDDEN], dtype::FP8_E4M3, &main_kv),
            main_kv_sf: Buffer::from_bytes(&layer0::weight_sf_shape(MAIN_KV, HIDDEN), dtype::F32,
                layer0::f32_bytes(&main_kv_scale)),
            kv_norm: kv_norm.try_into().map_err(|_| "DSpark kv_norm count")?,
            dflash_input: Buffer::zeros(&[capacity, INPUT], dtype::BF16),
            cast: Buffer::zeros(&[capacity, INPUT], dtype::FP8_E4M3),
            cast_sf: Buffer::zeros(&[INPUT / SF_WORD * words], dtype::I32),
            projected: Buffer::zeros(&[capacity, HIDDEN], dtype::BF16),
            normed: Buffer::zeros(&[capacity, HIDDEN], dtype::FP8_E4M3),
            normed_sf: Buffer::zeros(&[HIDDEN / SF_WORD * words], dtype::I32),
            main_k: Buffer::zeros(&[capacity, MAIN_KV], dtype::BF16),
        })
    }

    fn check_rows(&self, rows: usize) -> Result<(), String> {
        if (1..=self.capacity).contains(&rows) {
            Ok(())
        } else {
            Err(format!("DSpark feature hook got {rows} rows, capacity {}", self.capacity))
        }
    }

    /// H1: `dflash_input[:, index * 5120..][..5120] = mean_j trunk[:, j, :]`.
    pub(super) fn store_input(&self, trunk: &Buffer, rows: usize, index: usize) -> Result<(), String> {
        self.check_rows(rows)?;
        if index >= FEATURE_LAYERS || trunk.dtype != dtype::BF16 || !trunk.is_device()
            || !trunk.is_contiguous() || trunk.bytes_len() != rows * HC_MULT * HIDDEN * 2
            || trunk.address() % 32 != 0
        {
            return Err("DSpark input store requires the dense [n, 4, 5120] bf16 HC trunk".into());
        }
        let mut out = self.dflash_input.tensor.data.cast::<u8>().wrapping_add(index * HIDDEN * 2).cast::<c_void>();
        let mut x = trunk.tensor.data;
        let mut n = rows as i32;
        let mut out_stride = INPUT as i32;
        self.store_module.launch_grid(
            self.store_fn, input_store_grid(rows), 128, 0,
            &mut args![out, x, n, out_stride],
            "DSpark dflash_input_store",
        )?;
        if check_due() {
            self.check_input(trunk, rows, index)?;
        }
        Ok(())
    }

    /// H2-H4 over the `rows` main-model rows whose positions and SWA slots are given.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_and_store(
        &self,
        geo: &Geo,
        rows: usize,
        native_kv: &NativeDecodeKv,
        rings: &[SwaCache],
        rope: &Buffer,
        positions: &Buffer,
        slots: &Buffer,
    ) -> Result<(), String> {
        self.check_rows(rows)?;
        if rings.len() != FEATURE_LAYERS || geo.hidden != HIDDEN || geo.head_dim != KV_HEAD_DIM
            || positions.shape != [rows] || slots.shape != [rows]
        {
            return Err("DSpark feature projection requires three draft rings and one position per row".into());
        }
        let words = sf_word_stride(rows);
        // H2: the activation cast, written in the packed MN-major ue8m0 layout DeepGEMM's
        // packed `sfa` takes (byte `w * 4 * align4(n) + 4 * t + g % 4` holds group g of row t).
        // A tail dispatch of 32 short prompts has 32 x 144 = 4608 rows. DeepInfer's
        // `per_token_cast_impl` switches to its large-batch instance above 4096 rows: with
        // `DS41F_R11_NATIVE_CAST_15360_LARGE_DIR` set, that instance runs the whole dispatch.
        // Without it, the small-batch instance runs per 4096-row chunk at the chunk's offset in
        // the same scale layout (the cast is row-independent; a recorded fallback).
        let mut out_sf_stride = (words * 4) as i32;
        if let Some((module, function)) = self.cast_large.as_ref().filter(|_| rows > CAST_SMALL_BATCH_ROWS) {
            let mut out = self.cast.tensor.data;
            let mut out_sf = self.cast_sf.tensor.data;
            let mut x = self.dflash_input.tensor.data;
            let mut num_tokens = rows as i32;
            module.launch_grid(
                *function, cast_grid(rows), 32, 0,
                &mut args![out, out_sf, x, num_tokens, out_sf_stride],
                "DSpark per_token_cast (large batch)",
            )?;
        }
        let chunked = if self.cast_large.is_some() && rows > CAST_SMALL_BATCH_ROWS { 0 } else { rows };
        for start in (0..chunked).step_by(CAST_SMALL_BATCH_ROWS) {
            let chunk = (rows - start).min(CAST_SMALL_BATCH_ROWS);
            let mut out = self.cast.tensor.data.cast::<u8>().wrapping_add(start * INPUT).cast::<c_void>();
            let mut out_sf = self.cast_sf.tensor.data.cast::<u8>().wrapping_add(start * 4).cast::<c_void>();
            let mut x = self.dflash_input.tensor.data.cast::<u8>().wrapping_add(start * INPUT * 2).cast::<c_void>();
            let mut num_tokens = chunk as i32;
            self.cast_module.launch_grid(
                self.cast_fn, cast_grid(chunk), 64, 0,
                &mut args![out, out_sf, x, num_tokens, out_sf_stride],
                "DSpark per_token_cast",
            )?;
        }
        let cast = Buffer::prefix(&self.cast, &[rows, INPUT]);
        let cast_sf = Buffer::reinterpreted(&self.cast_sf, &[rows, INPUT / SF_WORD], &[1, words as i64]);
        let projected = Buffer::prefix(&self.projected, &[rows, HIDDEN]);
        layer0::fp8_block_gemm(&cast, &cast_sf, &self.main_proj, &self.main_proj_sf, &projected, rows, INPUT, HIDDEN)
            .map_err(|error| format!("DSpark main_proj: {error}"))?;

        // H3: DeepInfer's `norm_tl(5120, eps 1e-20, e4m3, 32, TMA column-major packed ue8m0)`.
        let x_view = projected.view(&[1, rows, HIDDEN], &[(rows * HIDDEN) as i64, HIDDEN as i64, 1]);
        let normed = Buffer::prefix(&self.normed, &[1, rows, HIDDEN]);
        let plane = (words * 4) as i64;
        let groups4 = (HIDDEN / SF_WORD) as i64;
        let mut sf = self.normed_sf.view(&[1, rows, groups4 as usize, 4], &[groups4 * plane, 4, plane, 1]);
        sf.dtype = dtype::U8;
        let norm_args = layer0::NormArgs {
            flags: layer0::NORM_DO_FP8_CAST | layer0::NORM_TMA_ALIGNED_SF | layer0::NORM_ROUND_SF
                | layer0::NORM_PACKED_UE8M0,
            xdim: 2,
            num_per_channels: SF_GROUP as i32,
            shared_sf_block_m: 0,
            reduce_dtype: dtype::F32,
            eps: geo.eps,
            out_scale: 1.0,
        };
        // SAFETY: every descriptor points at a live device buffer for the call; the entry
        // reads x and w and writes y and sf only.
        let code = unsafe {
            d41f_norm(&x_view, normed.out_ptr(), self.main_norm.ptr(), null(), null_mut(), &mut sf,
                null_mut(), null_mut(), &norm_args, ds41f_shim::stream::entry_or_refuse("d41f_norm"))
        };
        if code != status::OK {
            return Err(format!("DSpark main_norm: d41f_norm {code}: {}", layer0::last_error()));
        }
        let normed = Buffer::prefix(&self.normed, &[rows, HIDDEN]);
        let normed_sf = Buffer::reinterpreted(&self.normed_sf, &[rows, HIDDEN / SF_WORD], &[1, words as i64]);
        let main_k = Buffer::prefix(&self.main_k, &[rows, MAIN_KV]);
        layer0::fp8_block_gemm(&normed, &normed_sf, &self.main_kv, &self.main_kv_sf, &main_k, rows, HIDDEN, MAIN_KV)
            .map_err(|error| format!("DSpark main_kv_proj: {error}"))?;

        // H4: one ring-134 store per draft layer from its 512-column slice of main_k.
        for (layer, ring) in rings.iter().enumerate() {
            let input = Buffer::reinterpreted_at(&self.main_k, layer * KV_HEAD_DIM * 2,
                &[rows, KV_HEAD_DIM], &[MAIN_KV as i64, 1]);
            native_kv.store_swa_rows(ring, &input, &self.kv_norm[layer], rope, positions, slots)
                .map_err(|error| format!("DSpark draft ring {layer}: {error}"))?;
        }
        if check_due() {
            self.report(rows, slots)?;
        }
        Ok(())
    }

    /// `DS41F_R11_DSPARK_FEATURE_CHECK=1` (eager forwards only): recompute the first and last
    /// row of slice `index` with the shim's host reference of `dflash_input_store_tl` and
    /// compare the bytes.
    fn check_input(&self, trunk: &Buffer, rows: usize, index: usize) -> Result<(), String> {
        let trunk_row = HC_MULT * HIDDEN * 2;
        let mut equal = true;
        for row in checked_rows(rows) {
            let source = Buffer::reinterpreted_at(trunk, row * trunk_row, &[trunk_row / 2], &[1]).read()?;
            let mut expected = vec![0u8; HIDDEN * 2];
            let x = host_tensor(source.as_ptr().cast_mut(), &[1, HC_MULT, HIDDEN], &[(HC_MULT * HIDDEN) as i64, HIDDEN as i64, 1]);
            let mut out = host_tensor(expected.as_mut_ptr(), &[1, HIDDEN], &[HIDDEN as i64, 1]);
            // SAFETY: both descriptors cover the two host vectors above for the call.
            let code = unsafe { d41f_dflash_input_store_ref(&x, &mut out, HIDDEN as i32, HC_MULT as i32, null_mut()) };
            if code != status::OK {
                return Err(format!("d41f_dflash_input_store_ref: {code}: {}", layer0::last_error()));
            }
            let actual = Buffer::reinterpreted_at(&self.dflash_input, (row * INPUT + index * HIDDEN) * 2, &[HIDDEN], &[1])
                .read()?;
            equal &= actual == expected;
        }
        eprintln!("DS41F_R11_DSPARK_FEATURE_CHECK h1 slice={index} rows={rows} checked={:?} equal={equal}", checked_rows(rows));
        if !equal {
            return Err(format!("DSpark dflash_input slice {index} differs from the host reference"));
        }
        Ok(())
    }

    /// Digests of the first and last rows of the H2-H4 outputs, for comparison with a
    /// DeepInfer dump (`projection` output, `main_k`).
    fn report(&self, rows: usize, slots: &Buffer) -> Result<(), String> {
        let mut digests = Vec::new();
        for row in checked_rows(rows) {
            let projected = Buffer::reinterpreted_at(&self.projected, row * HIDDEN * 2, &[HIDDEN], &[1]).read()?;
            let main_k = Buffer::reinterpreted_at(&self.main_k, row * MAIN_KV * 2, &[MAIN_KV], &[1]).read()?;
            digests.push(format!("row{row}:projected={},main_k={}",
                &crate::tapio::sha256_hex(&projected)[..16], &crate::tapio::sha256_hex(&main_k)[..16]));
        }
        let stored = slots.read()?
            .chunks_exact(4)
            .filter(|word| i32::from_le_bytes([word[0], word[1], word[2], word[3]]) >= 0)
            .count();
        eprintln!("DS41F_R11_DSPARK_FEATURE_CHECK h2h4 rows={rows} stored_rows={stored} {}", digests.join(" "));
        Ok(())
    }
}

fn host_tensor(data: *mut u8, shape: &[usize], stride: &[i64]) -> Tensor {
    let mut tensor = Tensor {
        data: data.cast(),
        shape: [0; 4],
        stride: [0; 4],
        ndim: shape.len() as i32,
        dtype: dtype::BF16,
    };
    for (axis, (&extent, &step)) in shape.iter().zip(stride).enumerate() {
        tensor.shape[axis] = extent as i64;
        tensor.stride[axis] = step;
    }
    tensor
}

/// The DFlash layers' rotary table: `_dflash_spec` keeps the plain `RotaryEmbedding` at the
/// main `rope_theta` (`hugging_face/config.py:136-154`), the variant `compress_ratios` gives
/// the three draft entries (ratio 0), which is also layers 0 and 1's resident table.
pub(super) fn draft_rope(geo: &Geo, weights: &mut Weights, max_context: usize) -> Result<Buffer, String> {
    let first = layer0::R11_DRAFT_FIRST_LAYER;
    let variant = geo.rope_variant(first);
    if (1..FEATURE_LAYERS).any(|layer| geo.rope_variant(first + layer) != variant)
        || variant.schedule != crate::ref_layer0::RopeSchedule::Base
    {
        return Err("DSpark draft layers require one plain RoPE variant".into());
    }
    weights.kv_norm_resident_mut().cos_sin(variant, max_context, max_context)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dspark_targets_follow_the_checkpoint_layer_ids() {
        assert_eq!(target_index(36), None);
        assert_eq!(target_index(37), Some(0));
        assert_eq!(target_index(38), Some(1));
        assert_eq!(target_index(39), Some(2));
        assert_eq!(target_index(40), None);
        assert_eq!((INPUT, MAIN_KV), (15360, 1536));
    }

    #[test]
    fn dspark_launch_extents_match_the_tilelang_host_launches() {
        assert_eq!(input_store_grid(192), [192, 5, 1]);
        // ((num_tokens + 1) >> 1) * 15
        for rows in [1usize, 2, 3, 144, 192, 1024] {
            assert_eq!(cast_grid(rows)[0] as usize, ((rows + 1) >> 1) * 15);
        }
        // alloc_scaling_factors: [120 words, align(4n, 16) bytes] for the TMA column-major SF.
        assert_eq!(sf_word_stride(1) * 4, 16);
        assert_eq!(sf_word_stride(191) * 4, 192 * 4);
    }

    #[test]
    fn dspark_main_kv_rows_concatenate_in_draft_layer_order() {
        let parts: Vec<Vec<u8>> = (0..3u8).map(|layer| vec![layer + 1; KV_HEAD_DIM * HIDDEN]).collect();
        let scales: Vec<Vec<u8>> = (0..3u8).map(|layer| vec![120 + layer; 16 * 160]).collect();
        let (weight, scale) = merge_main_kv_rows(
            std::array::from_fn(|layer| parts[layer].as_slice()),
            std::array::from_fn(|layer| scales[layer].as_slice()),
        ).unwrap();
        assert_eq!(weight.len(), MAIN_KV * HIDDEN);
        assert_eq!(scale.len(), layer0::weight_sf_shape(MAIN_KV, HIDDEN).iter().product::<usize>());
        for layer in 0..3 {
            assert!(weight[layer * KV_HEAD_DIM * HIDDEN..(layer + 1) * KV_HEAD_DIM * HIDDEN]
                .iter().all(|&byte| byte == layer as u8 + 1));
            let block = &scale[layer * 16 * 160..(layer + 1) * 16 * 160];
            assert!(block.iter().all(|&value| value == f32::exp2(f32::from(120 + layer as u8) - 127.0)));
        }
        let short = vec![0u8; 3];
        assert!(merge_main_kv_rows([&parts[0], &short, &parts[2]],
            std::array::from_fn(|layer| scales[layer].as_slice())).is_err());
    }

    #[test]
    fn dspark_host_reference_is_the_four_way_mean() {
        // The check helper's oracle: bf16(0.25 * sum_j x[r, j, c]).
        let rows = 2;
        let bits = |value: f32| ((value.to_bits() + 0x7fff + ((value.to_bits() >> 16) & 1)) >> 16) as u16;
        let mut source = Vec::with_capacity(rows * HC_MULT * HIDDEN * 2);
        for row in 0..rows {
            for path in 0..HC_MULT {
                for column in 0..HIDDEN {
                    let value = (row + 2 * path) as f32 + (column % 7) as f32 * 0.5;
                    source.extend_from_slice(&bits(value).to_le_bytes());
                }
            }
        }
        let mut out = vec![0u8; rows * HIDDEN * 2];
        let x = host_tensor(source.as_mut_ptr(), &[rows, HC_MULT, HIDDEN], &[(HC_MULT * HIDDEN) as i64, HIDDEN as i64, 1]);
        let mut y = host_tensor(out.as_mut_ptr(), &[rows, HIDDEN], &[HIDDEN as i64, 1]);
        let code = unsafe { d41f_dflash_input_store_ref(&x, &mut y, HIDDEN as i32, HC_MULT as i32, null_mut()) };
        assert_eq!(code, status::OK, "{}", layer0::last_error());
        for row in 0..rows {
            for column in [0usize, 1, 6, 5119] {
                let expected = row as f32 + 3.0 + (column % 7) as f32 * 0.5;
                let at = (row * HIDDEN + column) * 2;
                assert_eq!(u16::from_le_bytes([out[at], out[at + 1]]), bits(expected), "row {row} column {column}");
            }
        }
    }
}
