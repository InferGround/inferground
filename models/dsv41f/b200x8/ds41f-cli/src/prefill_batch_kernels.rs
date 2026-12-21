//! Launch bindings for the pinned DeepInfer CP=1 prefill cache kernels.

use super::decode_native_kv::{args, Handle, Module};
use super::prefill_batch_metadata::{LoadPlan, PrefillBatchMetadata};
use super::{dtype, i32_bytes, Buffer, SwaCache, KV_HEAD_DIM};
use crate::layer0::{self, PackedCache, ORIGINAL_CA_BLOCK_STRIDE, PACKED_KV_BYTES_PER_TOKEN};
use crate::model40::native_index_k_page_stride;
use core::ffi::CStr;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ptr::from_mut;

/// The SWA ring size: 129, or DeepInfer's 134 under nextn 5.
fn swa_ring() -> usize {
    crate::decode40::decode_scheduler::r11_swa_ring()
}
const SWA_WINDOW: usize = 128;
const SWA_RECORD_BYTES: usize = 528;
const INDEX_ROW_BYTES: usize = 64;
const PREFILL_COMPRESS: &str = "native ratio-2 prefill compressor";
const PREFILL_SWA_LOAD: &str = "native prefill SWA gather";
const PREFILL_SWA_EXPAND: &str = "native prefill SWA index expansion";
const PREFILL_CA_LOAD: &str = "native prefill CA gather";
const PREFILL_INDEX_K_LOAD: &str = "native prefill index K gather";
const ORIGINAL_CA_ENV: &str = "DS41F_R10_ORIGINAL_CA_STRIDE";
const ORIGINAL_CA_SOURCE: &str = "76be5d7faa95fde3000e4d23e61a31d34d136a45828f5b5e72011ad68754983d";
const ORIGINAL_CA_IMAGES: [(&str, &str, &str); 2] = [
    (
        "DS41F_R10_NATIVE_PREFILL_ORIGINAL_LOAD_CA_64_DIR",
        "ffa210f51f942e98aaff8e4e061cd767d585c51cca51593f70b961eebfc09c6d",
        "5fb1f9189f4642a70e0211669386a631a51d2b0b1150503809558044cf103adc",
    ),
    (
        "DS41F_R10_NATIVE_PREFILL_ORIGINAL_LOAD_CA_128_DIR",
        "ffa210f51f942e98aaff8e4e061cd767d585c51cca51593f70b961eebfc09c6d",
        "125487fc1670fa5ba1b85aad91f8545840a819a20059a61f4a07feb69390fa8b",
    ),
];

pub(super) fn original_ca_requested() -> Result<bool, String> {
    match std::env::var(ORIGINAL_CA_ENV).as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        _ => Err(format!("{ORIGINAL_CA_ENV} must be 0 or 1")),
    }
}

fn check_stream(expected: Handle) -> Result<(), String> {
    if !crate::cudamem::device_mode()
        || expected.is_null()
        || ds41f_shim::stream::current() != expected
        || crate::cudamem::copy_stream() != expected
    {
        return Err("Native prefill metadata requires the same installed CUDA stream for staging and launch".into());
    }
    Ok(())
}

fn upload_i32(shape: &[usize], data: &[i32]) -> Result<Buffer, String> {
    let mut buffer = Buffer::overwritten(shape, dtype::I32);
    buffer.upload(&i32_bytes(data))?;
    Ok(buffer)
}

#[derive(Debug, PartialEq)]
struct LoadShape {
    segments: i32,
    rows: usize,
    min_blocks: usize,
}

fn checked_load(plan: &LoadPlan, page_rows: usize) -> Result<LoadShape, String> {
    let mut rows = 0;
    let mut min_blocks = 0;
    let segments = i32::try_from(plan.segments.len()).map_err(|e| e.to_string())?;
    for &[block, begin, end, dest] in &plan.segments {
        if block < -1 || begin < 0 || begin >= end || end as usize > page_rows || dest != rows {
            return Err("Invalid native prefill gather segment or overlapping destination".into());
        }
        rows = rows
            .checked_add(end - begin)
            .ok_or("Native prefill gather row count overflowed")?;
        if block >= 0 {
            min_blocks = min_blocks.max(block as usize + 1);
        }
    }
    if rows != plan.total_k || rows == 0 || rows > i32::MAX / KV_HEAD_DIM as i32 {
        return Err("Invalid native prefill gather row count".into());
    }
    Ok(LoadShape {
        segments,
        rows: rows as usize,
        min_blocks,
    })
}

struct StagedLoad {
    shape: LoadShape,
    segments: Buffer,
}

impl StagedLoad {
    fn upload(plan: &LoadPlan, shape: LoadShape) -> Result<Self, String> {
        let segments = upload_i32(&[shape.segments as usize, 4], plan.segments.as_flattened())?;
        Ok(Self { shape, segments })
    }

    fn output_matches(&self, buffer: &Buffer, blocks: usize) -> bool {
        blocks >= self.shape.min_blocks
            && exact_buffer(buffer, dtype::BF16, &[self.shape.rows, KV_HEAD_DIM])
    }
}

fn ratio_page(ratio: usize) -> Result<usize, String> {
    match ratio {
        1 => Ok(128),
        2 => Ok(64),
        _ => Err(format!(
            "Native prefill kernels do not support compression ratio {ratio}"
        )),
    }
}

fn checked_compressor(metadata: &PrefillBatchMetadata) -> Result<Option<Vec<i32>>, String> {
    let seqs = metadata.state_block_idx.len();
    let q = &metadata.cu_seqlens_q;
    let k = &metadata.cu_seqlens_k;
    if seqs == 0
        || seqs > 32
        || q.len() != seqs + 1
        || k.len() != seqs + 1
        || q[0] != 0
        || k[0] != 0
        || q[seqs] as usize != metadata.positions.len()
        || metadata.positions.len() > layer0::r11_prefill_capacity()
        || metadata.state_block_idx.iter().any(|&slot| slot < 0)
    {
        return Err("Invalid native prefill cumulative lengths or state blocks".into());
    }

    let ratio2 = metadata.by_ratio.get(&2);
    if ratio2.is_some_and(|r| {
        r.cu_compressed_seqlens_q.len() != seqs + 1 || r.cu_compressed_seqlens_q[0] != 0
    }) {
        return Err("Invalid native prefill ratio-2 compressed boundaries".into());
    }

    let mut mapping = Vec::new();
    let mut seen_slots = std::collections::BTreeSet::new();
    for seq in 0..seqs {
        if q[seq + 1] <= q[seq]
            || k[seq + 1] <= k[seq]
            || !seen_slots.insert(metadata.state_block_idx[seq])
        {
            return Err("Invalid native prefill sequence or aliased state blocks".into());
        }
        let q_len = q[seq + 1] - q[seq];
        let k_len = k[seq + 1] - k[seq];
        if k_len < q_len || i64::from(k_len) > crate::layer0::model_context_limit() as i64 {
            return Err("Invalid native prefill sequence length".into());
        }
        if let Some(ratio2) = ratio2 {
            let c = &ratio2.cu_compressed_seqlens_q;
            let rows = (k_len / 2 - (k_len - q_len) / 2).max(1);
            if c[seq].checked_add(rows) != Some(c[seq + 1]) {
                return Err("Invalid native prefill ratio-2 compressed length".into());
            }
            mapping.extend(std::iter::repeat_n(seq as i32, rows as usize));
        }
    }
    Ok(ratio2.map(|_| mapping))
}

struct StagedCompressor {
    cu_q: Buffer,
    cu_k: Buffer,
    cu_c: Buffer,
    state_slots: Buffer,
    compressed_to_seq: Buffer,
    min_slots: usize,
}

impl StagedCompressor {
    fn upload(meta: &PrefillBatchMetadata, mapping: &[i32]) -> Result<Self, String> {
        let cu_c = &meta.by_ratio[&2].cu_compressed_seqlens_q;
        Ok(Self {
            cu_q: upload_i32(&[meta.cu_seqlens_q.len()], &meta.cu_seqlens_q)?,
            cu_k: upload_i32(&[meta.cu_seqlens_k.len()], &meta.cu_seqlens_k)?,
            cu_c: upload_i32(&[cu_c.len()], cu_c)?,
            state_slots: upload_i32(&[meta.state_block_idx.len()], &meta.state_block_idx)?,
            compressed_to_seq: upload_i32(&[mapping.len()], mapping)?,
            min_slots: *meta.state_block_idx.iter().max().unwrap() as usize + 1,
        })
    }
}

/// Owns the device tables reused by every layer in a prefill dispatch.
/// Keep this owner through the last layer launch on the stream where it was staged.
pub(super) struct NativePrefillMetadata {
    stream: Handle,
    total_q: usize,
    swa_pivots: Buffer,
    swa_slots: Buffer,
    swa_slot_blocks: usize,
    swa_history: StagedLoad,
    compressed_gathers: BTreeMap<usize, StagedLoad>,
    compressor: Option<StagedCompressor>,
}

impl NativePrefillMetadata {
    pub(super) fn stage(metadata: &PrefillBatchMetadata) -> Result<Self, String> {
        let stream = ds41f_shim::stream::current();
        check_stream(stream)?;
        let mapping = checked_compressor(metadata)?;
        let swa_shape = checked_load(&metadata.swa_history, swa_ring())?;
        let total_q = metadata.positions.len();
        if swa_shape.rows != metadata.state_block_idx.len() * SWA_WINDOW
            || metadata.slot_mapping_store_swa.len() != total_q
            || metadata
                .slot_mapping_store_swa
                .iter()
                .any(|&slot| slot < -1)
            || metadata.kv_swa_full_index_pivots.len() != total_q
            || metadata
                .kv_swa_full_index_pivots
                .iter()
                .any(|&[a, b, c, d]| {
                    a < 0
                        || b < 0
                        || c < 0
                        || d < 0
                        || i64::from(a) + i64::from(b) > swa_shape.rows as i64
                        || i64::from(c) + i64::from(d) > (swa_shape.rows + total_q) as i64
                        || i64::from(b) + i64::from(d) > SWA_WINDOW as i64
                })
        {
            return Err("Invalid native prefill SWA pivots or history length".into());
        }

        let compressed_gathers = metadata
            .by_ratio
            .iter()
            .map(|(&ratio, row)| {
                let page = ratio_page(ratio)?;
                let shape = checked_load(&row.gather, page)?;
                Ok((ratio, StagedLoad::upload(&row.gather, shape)?))
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            stream,
            total_q,
            swa_pivots: upload_i32(
                &[total_q, 4],
                metadata.kv_swa_full_index_pivots.as_flattened(),
            )?,
            swa_slot_blocks: metadata
                .slot_mapping_store_swa
                .iter()
                .copied()
                .filter(|&slot| slot >= 0)
                .map(|slot| slot as usize / swa_ring() + 1)
                .max()
                .unwrap_or(0),
            swa_slots: upload_i32(&[total_q], &metadata.slot_mapping_store_swa)?,
            swa_history: StagedLoad::upload(&metadata.swa_history, swa_shape)?,
            compressed_gathers,
            compressor: mapping
                .map(|mapping| StagedCompressor::upload(metadata, &mapping))
                .transpose()?,
        })
    }

    /// DeepInfer's `slot_mapping_store_swa` of this dispatch (the last ring
    /// rows of each request, -1 elsewhere), which the DSpark draft rings share.
    pub(super) fn swa_slot_mapping(&self) -> &Buffer {
        &self.swa_slots
    }

    fn compressed(&self, ratio: usize) -> Result<&StagedLoad, String> {
        self.compressed_gathers
            .get(&ratio)
            .ok_or_else(|| format!("Missing native prefill ratio-{ratio} gather metadata"))
    }
}

fn exact_buffer(buffer: &Buffer, expected_dtype: i32, shape: &[usize]) -> bool {
    buffer.is_device()
        && buffer.dtype == expected_dtype
        && buffer.shape == shape
        && buffer.is_contiguous()
}

fn swa_cast_back_input_stride(input: &Buffer, rows: usize, strided_swa: bool) -> Result<i32, String> {
    let shape = [rows, KV_HEAD_DIM];
    if !strided_swa && exact_buffer(input, dtype::BF16, &shape) {
        return Ok(KV_HEAD_DIM as i32);
    }
    let pitch = layer0::PREFILL_SWA_PROJECTION_STRIDE;
    if strided_swa && input.is_device() && input.dtype == dtype::BF16
        && input.shape == shape && input.tensor.ndim == 2
        && input.tensor.stride[..2] == [pitch as i64, 1]
        && input.address() % 32 == 0 && Some(input.bytes_len()) == swa_projection_view_bytes(rows)
    {
        Ok(pitch as i32)
    } else {
        Err("Invalid native prefill SWA cast-back input layout".into())
    }
}

fn swa_projection_view_bytes(rows: usize) -> Option<usize> {
    (1..=layer0::r11_prefill_capacity()).contains(&rows).then(|| {
        ((rows - 1) * layer0::PREFILL_SWA_PROJECTION_STRIDE + KV_HEAD_DIM) * size_of::<u16>()
    })
}

fn fp32_strided(buffer: &Buffer, shape: &[usize], inner_strides: &[i64]) -> bool {
    if !buffer.is_device()
        || buffer.dtype != dtype::F32
        || buffer.shape != shape
        || buffer.tensor.ndim as usize != shape.len()
        || &buffer.tensor.stride[1..shape.len()] != inner_strides
        || buffer.address() % 32 != 0
    {
        return false;
    }
    let row_elements = shape[1..].iter().product::<usize>();
    let Ok(outer) = usize::try_from(buffer.tensor.stride[0]) else {
        return false;
    };
    outer >= row_elements
        && outer % 8 == 0
        && (shape[0] - 1)
            .checked_mul(outer)
            .and_then(|offset| offset.checked_add(row_elements))
            .and_then(|elements| elements.checked_mul(4))
            .is_some_and(|bytes| bytes <= buffer.bytes_len())
}

fn overlaps(a: &Buffer, b: &Buffer) -> bool {
    let (a0, b0) = (a.address(), b.address());
    a0 < b0.saturating_add(b.bytes_len()) && b0 < a0.saturating_add(a.bytes_len())
}

struct Kernel {
    module: Module,
    function: Handle,
}

impl Kernel {
    fn load(env: &str, digest: &str, symbol: &CStr) -> Result<Self, String> {
        let module = Module::load(env, digest)?;
        let function = module.function(symbol)?;
        Ok(Self { module, function })
    }

    fn launch(
        &self,
        grid: [u32; 3],
        block: u32,
        args: &mut [Handle],
        name: &'static str,
    ) -> Result<(), String> {
        self.module
            .launch_grid(self.function, grid, block, 0, args, name)
    }
}

struct GatherKernels {
    page64: Kernel,
    page128: Kernel,
}

impl GatherKernels {
    fn kernel(&self, page: usize) -> &Kernel {
        if page == 64 {
            &self.page64
        } else {
            &self.page128
        }
    }
}

/// Modules stay loaded on the dispatch's CUDA context while their kernels run.
pub(super) struct NativePrefillKernels {
    compressor: Kernel,
    compressor_tail: Handle,
    load_swa: Kernel,
    swa_cast_back: Kernel,
    store_swa: Kernel,
    cat_index: Kernel,
    expand_swa: Kernel,
    load_ca: GatherKernels,
    original_ca_enqueues: Option<Cell<[u64; 2]>>,
    load_index_k: GatherKernels,
}

impl NativePrefillKernels {
    pub(super) fn load() -> Result<Self, String> {
        check_stream(ds41f_shim::stream::current())?;
        let compressor = Kernel::load(
            "DS41F_R10_NATIVE_PREFILL_COMPRESS_R2_DIR",
            "a044f35ed0b626421f37bf660ab42cc5609550e437aa4e13cbb43d2dafb8ce8a",
            c"_compress_and_update_state_prefill_kernel",
        )?;
        let compressor_tail = compressor
            .module
            .function(c"_compress_and_update_state_prefill_kernel_1")?;
        let gather_symbol = c"_load_paged_kv_cache_kernel";
        let original_ca = original_ca_requested()?;
        let [(ca64_env, ca64_sha), (ca128_env, ca128_sha)] = if original_ca {
            ORIGINAL_CA_IMAGES.map(|(env, sha, _)| (env, sha))
        } else {
            [
                ("DS41F_R10_NATIVE_PREFILL_LOAD_CA_64_DIR",
                    "a782e27d9d699f3a818880deb8f9634fa67bdd4b3d84996d4c85127c37bc334e"),
                ("DS41F_R10_NATIVE_PREFILL_LOAD_CA_128_DIR",
                    "ec5f5e78a5c82c950ee1f1ed05c688a451cb90287227f335e92ca0ec2c45e550"),
            ]
        };
        Ok(Self {
            compressor,
            compressor_tail,
            load_swa: Kernel::load(
                if swa_ring() == 134 { "DS41F_R11_NATIVE_PREFILL_LOAD_SWA_R134_DIR" } else { "DS41F_R10_NATIVE_PREFILL_LOAD_SWA_DIR" },
                if swa_ring() == 134 { "d2291dec54104c621292b6713d8c50c2831fe0ae4feff5588339fb2d08315de0" }
                else { "eaeacf92e03ee2e2f5929fb2d502214d64cb2bc7cfde48758400fa960506d552" },
                gather_symbol,
            )?,
            swa_cast_back: Kernel::load(
                "DS41F_R10_NATIVE_PREFILL_SWA_CAST_BACK_DIR",
                "137e28be551725e0e5c46025e00f69f427a08dfb5a759857cc6605f874fe8092",
                c"_fused_norm_rope_hadamard_cast_store_kvcache_kernel",
            )?,
            store_swa: Kernel::load(
                if swa_ring() == 134 { "DS41F_R11_NATIVE_PREFILL_STORE_SWA_R134_DIR" } else { "DS41F_R10_NATIVE_PREFILL_STORE_SWA_DIR" },
                if swa_ring() == 134 { "fe102f910e83cffaae42854a9f82557b98c05716f3887c8558ea27583b578963" }
                else { "b55673f6cde8f60fe1a88aed4a1543a40fc76eb123b9f111fbf7b99d4de2cb77" },
                c"_store_kv_cache_kernel",
            )?,
            cat_index: Kernel::load(
                "DS41F_R10_NATIVE_PREFILL_CAT_INDEX_DIR",
                "ea8b009cc8c0f8ad4a4c7b887749591552892972cb3d1c7459529a3859a75c9d",
                c"_kv_index_cat_kernel",
            )?,
            expand_swa: Kernel::load(
                "DS41F_R10_NATIVE_PREFILL_EXPAND_SWA_DIR",
                "7b3c288a6efa5977a64eec036fbf138af1c1fd753aec085946db8b797f94a899",
                c"_expand_swa_index_kernel",
            )?,
            load_ca: GatherKernels {
                page64: Kernel::load(ca64_env, ca64_sha, gather_symbol)?,
                page128: Kernel::load(ca128_env, ca128_sha, gather_symbol)?,
            },
            original_ca_enqueues: original_ca.then(|| Cell::new([0; 2])),
            load_index_k: GatherKernels {
                page64: Kernel::load(
                    "DS41F_R10_NATIVE_PREFILL_LOAD_INDEX_K_64_DIR",
                    "0973d96345707da9f4fb20fe9017d1de0c1450631f6840752d2bce484ae4c45a",
                    gather_symbol,
                )?,
                page128: Kernel::load(
                    "DS41F_R10_NATIVE_PREFILL_LOAD_INDEX_K_128_DIR",
                    "c34d8deb3f27585c14498e925856bf3e27d5ca78437c12c1bdb7f6429ea6b3dd",
                    gather_symbol,
                )?,
            },
        })
    }

    /// The ratio-1 caller uses the projected BF16 directly, as in DeepInfer.
    pub(super) fn compress_r2(
        &self,
        meta: &NativePrefillMetadata,
        score: &Buffer,
        latent: &Buffer,
        state: &mut Buffer,
    ) -> Result<Buffer, String> {
        check_stream(meta.stream)?;
        let staged = meta
            .compressor
            .as_ref()
            .ok_or("Missing native prefill compressor metadata")?;
        let [slots, ring, 2, KV_HEAD_DIM] = state.shape.as_slice() else {
            return Err("Native prefill compressor state must be [slots,ring,2,512]".into());
        };
        if *slots < staged.min_slots
            || *ring < 2
            || !fp32_strided(state, &[*slots, *ring, 2, KV_HEAD_DIM], &[1024, 512, 1])
            || !fp32_strided(score, &[meta.total_q, KV_HEAD_DIM], &[1])
            || !fp32_strided(latent, &[meta.total_q, KV_HEAD_DIM], &[1])
            || overlaps(state, score)
            || overlaps(state, latent)
        {
            return Err("Invalid native prefill compressor state or projection layout".into());
        }
        let mut ring = i32::try_from(*ring).map_err(|e| e.to_string())?;
        let mut total_q = meta.total_q as i32;
        let mut seqs = staged.state_slots.shape[0] as i32;
        let mut total_c = staged.compressed_to_seq.shape[0] as i32;
        let output = Buffer::overwritten(&[total_c as usize, KV_HEAD_DIM], dtype::BF16);
        let mut mapping = staged.compressed_to_seq.tensor.data;
        let mut cu_q = staged.cu_q.tensor.data;
        let mut cu_k = staged.cu_k.tensor.data;
        let mut cu_c = staged.cu_c.tensor.data;
        let mut output_ptr = output.tensor.data;
        let mut latent_ptr = latent.tensor.data;
        let mut score_ptr = score.tensor.data;
        let mut state_slots = staged.state_slots.tensor.data;
        let mut state_ptr = state.tensor.data;
        let mut latent_stride = latent.tensor.stride[0];
        let mut score_stride = score.tensor.stride[0];
        let mut state_stride = state.tensor.stride[0];
        self.compressor.launch(
            [total_c as u32, 1, 1],
            64,
            &mut args![
                mapping,
                cu_c,
                cu_k,
                cu_q,
                output_ptr,
                latent_ptr,
                score_ptr,
                state_slots,
                state_ptr,
                latent_stride,
                score_stride,
                ring,
                state_stride,
                total_c
            ],
            PREFILL_COMPRESS,
        )?;
        self.compressor.module.launch_grid(
            self.compressor_tail,
            [seqs as u32, 32.min(ring).min(total_q) as u32, 1],
            256,
            0,
            &mut args![
                cu_k,
                cu_q,
                latent_ptr,
                score_ptr,
                state_slots,
                state_ptr,
                latent_stride,
                seqs,
                score_stride,
                ring,
                state_stride,
                total_q
            ],
            "native ratio-2 prefill compressor tail",
        )?;
        Ok(output)
    }

    pub(super) fn cast_back_swa(
        &self,
        meta: &NativePrefillMetadata,
        input: &Buffer,
        norm: &Buffer,
        rope: &Buffer,
        positions: &Buffer,
        output: &mut Buffer,
        strided_swa: bool,
    ) -> Result<(), String> {
        check_stream(meta.stream)?;
        let mut input_stride = swa_cast_back_input_stride(input, meta.total_q, strided_swa)?;
        if !exact_buffer(norm, dtype::BF16, &[KV_HEAD_DIM])
            || rope.shape.len() != 2
            || rope.shape[1] != 64
            || rope.dtype != dtype::F32
            || !rope.is_device()
            || !rope.is_contiguous()
            || !exact_buffer(positions, dtype::I32, &[meta.total_q])
            || !exact_buffer(output, dtype::BF16, &[meta.total_q, KV_HEAD_DIM])
            || overlaps(input, output)
        {
            return Err("Invalid native prefill SWA cast-back layout".into());
        }
        let mut cos = rope.tensor.data;
        let mut sin = cos.cast::<f32>().wrapping_add(32);
        let mut out = output.tensor.data;
        let mut positions = positions.tensor.data;
        let mut weight = norm.tensor.data;
        let mut input = input.tensor.data;
        let mut rope_stride = 64_i32;
        let mut rows = meta.total_q as i32;
        self.swa_cast_back.module.launch_grid(
            self.swa_cast_back.function,
            [meta.total_q.div_ceil(4) as u32, 1, 1],
            128,
            512,
            &mut args![
                cos,
                out,
                positions,
                sin,
                weight,
                input,
                rope_stride,
                rows,
                input_stride
            ],
            "native prefill SWA cast back",
        )
    }

    pub(super) fn swa_history_rows(&self, meta: &NativePrefillMetadata) -> usize {
        meta.swa_history.shape.rows
    }

    pub(super) fn ca_rows(
        &self,
        meta: &NativePrefillMetadata,
        ratio: usize,
    ) -> Result<usize, String> {
        Ok(meta.compressed(ratio)?.shape.rows)
    }

    /// Load history before enqueueing stores into the same SWA rings.
    pub(super) fn load_swa(
        &self,
        meta: &NativePrefillMetadata,
        cache: &SwaCache,
        output: &mut Buffer,
    ) -> Result<(), String> {
        check_stream(meta.stream)?;
        let load = &meta.swa_history;
        let geo = &cache.geo;
        if geo.ring != swa_ring()
            || geo.window != SWA_WINDOW
            || geo.token_bytes != SWA_RECORD_BYTES
            || geo.block_stride < swa_ring() * SWA_RECORD_BYTES
            || geo.block_stride % 32 != 0
            || !exact_buffer(&cache.bytes, dtype::U8, &[geo.record_bytes()])
            || !load.output_matches(output, geo.num_state_slots)
            || overlaps(&cache.bytes, output)
        {
            return Err("Invalid native prefill SWA cache or gather output layout".into());
        }
        let mut values = cache.bytes.tensor.data;
        let mut scales = values.cast::<u8>().wrapping_add(KV_HEAD_DIM);
        let mut output = output.tensor.data;
        let mut segments = load.segments.tensor.data;
        let mut count = load.shape.segments;
        let mut row_stride = SWA_RECORD_BYTES as i32;
        let mut block_stride = i32::try_from(geo.block_stride).map_err(|e| e.to_string())?;
        self.load_swa.launch(
            [count as u32, 5, 1],
            256,
            &mut args![
                output,
                scales,
                values,
                segments,
                count,
                row_stride,
                block_stride,
                row_stride,
                block_stride
            ],
            PREFILL_SWA_LOAD,
        )
    }

    pub(super) fn expand_swa(&self, meta: &NativePrefillMetadata) -> Result<Buffer, String> {
        check_stream(meta.stream)?;
        let indices = Buffer::overwritten(&[meta.total_q, SWA_WINDOW], dtype::I32);
        let mut output = indices.tensor.data;
        let mut pivots = meta.swa_pivots.tensor.data;
        let mut rows = meta.total_q as i32;
        self.expand_swa.launch(
            [meta.total_q.div_ceil(4) as u32, 1, 1],
            128,
            &mut args![output, pivots, rows],
            PREFILL_SWA_EXPAND,
        )?;
        Ok(indices)
    }

    /// Expand YOCO consumer pivots (`yoco_consumer_swa_pivots`) with the same kernel.
    /// Each consumer pivot narrows the corresponding full pivot, so the full pivots' bounds
    /// checks in `NativePrefillMetadata::stage` cover it; this checks the narrowing itself.
    /// Returns the expanded indices and the staged pivots; the caller keeps both for the
    /// dispatch, as `NativePrefillMetadata` keeps its own staged inputs.
    pub(super) fn expand_swa_pivots(
        &self,
        meta: &NativePrefillMetadata,
        full: &[[i32; 4]],
        pivots: &[[i32; 4]],
    ) -> Result<(Buffer, Buffer), String> {
        check_stream(meta.stream)?;
        if pivots.len() != meta.total_q
            || full.len() != meta.total_q
            || pivots.iter().zip(full).any(|(&[a, b, c, d], &[fa, fb, fc, fd])| {
                b < 0 || d < 0 || b > fb || d > fd || b + d < 1
                    || a != fa + (fb - b) || c + d != fc + fd
            })
        {
            return Err("YOCO consumer SWA pivots must narrow the full pivots".into());
        }
        let staged = upload_i32(&[meta.total_q, 4], pivots.as_flattened())?;
        let indices = Buffer::overwritten(&[meta.total_q, SWA_WINDOW], dtype::I32);
        let mut output = indices.tensor.data;
        let mut pivots = staged.tensor.data;
        let mut rows = meta.total_q as i32;
        self.expand_swa.launch(
            [meta.total_q.div_ceil(4) as u32, 1, 1],
            128,
            &mut args![output, pivots, rows],
            PREFILL_SWA_EXPAND,
        )?;
        Ok((indices, staged))
    }

    pub(super) fn store_swa(
        &self,
        meta: &NativePrefillMetadata,
        cache: &mut SwaCache,
        input: &Buffer,
    ) -> Result<(), String> {
        check_stream(meta.stream)?;
        let geo = &cache.geo;
        if geo.ring != swa_ring()
            || geo.token_bytes != SWA_RECORD_BYTES
            || meta.swa_slot_blocks > geo.num_state_slots
            || geo.block_stride < swa_ring() * SWA_RECORD_BYTES
            || geo.block_stride % 32 != 0
            || !exact_buffer(&cache.bytes, dtype::U8, &[geo.record_bytes()])
            || !exact_buffer(input, dtype::BF16, &[meta.total_q, KV_HEAD_DIM])
            || overlaps(&cache.bytes, input)
        {
            return Err("Invalid native prefill SWA store layout".into());
        }
        let mut input = input.tensor.data;
        let mut values = cache.bytes.tensor.data;
        let mut scales = values.cast::<u8>().wrapping_add(KV_HEAD_DIM);
        let mut slots = meta.swa_slots.tensor.data;
        let mut rows = meta.total_q as i32;
        let mut blocks = i32::try_from(geo.num_state_slots).map_err(|e| e.to_string())?;
        let mut row_stride = SWA_RECORD_BYTES as i32;
        let mut block_stride = i32::try_from(geo.block_stride).map_err(|e| e.to_string())?;
        self.store_swa.launch(
            [meta.total_q.div_ceil(8) as u32, 1, 1],
            64,
            &mut args![
                input,
                scales,
                values,
                slots,
                rows,
                blocks,
                row_stride,
                block_stride,
                row_stride,
                block_stride
            ],
            "native prefill SWA store",
        )
    }

    pub(super) fn cat_index(
        &self,
        meta: &NativePrefillMetadata,
        swa: &Buffer,
        ca: &Buffer,
    ) -> Result<Buffer, String> {
        check_stream(meta.stream)?;
        if !exact_buffer(swa, dtype::I32, &[meta.total_q, SWA_WINDOW])
            || !exact_buffer(ca, dtype::I32, &[meta.total_q, 512])
        {
            return Err("Invalid native prefill index concatenation inputs".into());
        }
        let output = Buffer::overwritten(&[meta.total_q, SWA_WINDOW + 512], dtype::I32);
        let mut swa_out = output.tensor.data;
        let mut ca_out = swa_out.cast::<i32>().wrapping_add(SWA_WINDOW);
        let mut swa = swa.tensor.data;
        let mut ca = ca.tensor.data;
        let mut rows = meta.total_q as i32;
        let mut current = rows;
        let mut history = meta.swa_history.shape.rows as i32;
        self.cat_index.launch(
            [meta.total_q.div_ceil(4) as u32, 1, 1],
            128,
            &mut args![ca, ca_out, swa, swa_out, current, history, rows],
            "native prefill concatenate SWA/CA indices",
        )?;
        Ok(output)
    }

    pub(super) fn original_ca_enqueues(&self) -> Option<[u64; 2]> {
        self.original_ca_enqueues.as_ref().map(Cell::get)
    }

    pub(super) fn original_ca_receipt(&self, before: [u64; 2]) -> Result<serde_json::Value, String> {
        let after = self.original_ca_enqueues().ok_or("Original CA owner is missing")?;
        let launches = std::array::from_fn::<_, 2, _>(|i| after[i] - before[i]);
        if launches != [3, 1] {
            return Err(format!("Original CA did not gather all four source layers: {launches:?}"));
        }
        let images: Vec<_> = [64, 128].into_iter().zip(ORIGINAL_CA_IMAGES).zip(launches)
            .map(|((page, (_, cubin, key)), launches)| serde_json::json!({
                "page_rows": page, "cache_key": key, "cubin_sha256": cubin, "launches": launches,
            })).collect();
        Ok(serde_json::json!({
            "block_stride_bytes": ORIGINAL_CA_BLOCK_STRIDE,
            "value_nibble_block_stride": ORIGINAL_CA_BLOCK_STRIDE * 2,
            "source_sha256": ORIGINAL_CA_SOURCE,
            "symbol": "_load_paged_kv_cache_kernel",
            "images": images,
        }))
    }

    pub(super) fn load_ca(
        &self,
        meta: &NativePrefillMetadata,
        cache: &PackedCache,
        output: &mut Buffer,
    ) -> Result<(), String> {
        check_stream(meta.stream)?;
        let load = meta.compressed(cache.ratio)?;
        let page = ratio_page(cache.ratio)?;
        let stride = checked_ca_stride(cache, page, self.original_ca_enqueues.is_some())?;
        if !load.output_matches(output, cache.num_blocks) || overlaps(&cache.bytes, output) {
            return Err("Invalid native prefill CA gather output layout".into());
        }
        let mut values = cache.bytes.tensor.data;
        let mut scales = values.cast::<u8>().wrapping_add(KV_HEAD_DIM / 2);
        let mut output = output.tensor.data;
        let mut segments = load.segments.tensor.data;
        let mut count = load.shape.segments;
        let mut scale_block_stride = stride as i32;
        self.load_ca.kernel(page).launch(
            [count as u32, (page / 32) as u32, 1],
            256,
            &mut args![output, scales, values, segments, count, scale_block_stride],
            PREFILL_CA_LOAD,
        )?;
        if let Some(enqueues) = &self.original_ca_enqueues {
            let mut counts = enqueues.get();
            counts[usize::from(page == 128)] += 1;
            enqueues.set(counts);
        }
        Ok(())
    }

    pub(super) fn load_index_k(
        &self,
        meta: &NativePrefillMetadata,
        ratio: usize,
        pages: &Buffer,
    ) -> Result<(Buffer, Buffer), String> {
        check_stream(meta.stream)?;
        let load = meta.compressed(ratio)?;
        let page = ratio_page(ratio)?;
        let stride = native_index_k_page_stride(page);
        let blocks = pages.shape.first().copied().unwrap_or_default();
        if blocks == 0
            || blocks < load.shape.min_blocks
            || !exact_buffer(pages, dtype::U8, &[blocks, stride])
        {
            return Err("Invalid native prefill index-K page layout".into());
        }
        // The kernel's signed-char pointer sees the packed FP4 bytes as raw bits.
        let values = Buffer::overwritten(&[load.shape.rows, INDEX_ROW_BYTES], dtype::U8);
        let scales = Buffer::overwritten(&[load.shape.rows], dtype::I32);
        let mut cache_value = pages.tensor.data;
        let mut cache_scale = cache_value
            .cast::<u8>()
            .wrapping_add(page * INDEX_ROW_BYTES);
        let mut output_value = values.tensor.data;
        let mut output_scale = scales.tensor.data;
        let mut segments = load.segments.tensor.data;
        let mut count = load.shape.segments;
        let mut sf_stride = 1_i32;
        // Both planes step one page per `stride` bytes (the scale plane in 4-byte units).
        let mut sf_block_stride = (stride / 4) as i32;
        let mut value_stride = INDEX_ROW_BYTES as i32;
        let mut value_block_stride = stride as i32;
        self.load_index_k.kernel(page).launch(
            [count as u32, 1, 1],
            256,
            &mut args![
                output_value,
                cache_scale,
                cache_value,
                output_scale,
                segments,
                count,
                sf_stride,
                sf_block_stride,
                value_stride,
                value_block_stride
            ],
            PREFILL_INDEX_K_LOAD,
        )?;
        Ok((values, scales))
    }
}

fn checked_ca_stride(cache: &PackedCache, page: usize, original_ca: bool) -> Result<usize, String> {
    let stride = if original_ca { ORIGINAL_CA_BLOCK_STRIDE } else { page * PACKED_KV_BYTES_PER_TOKEN };
    if !matches!(page, 64 | 128)
        || cache.page != page
        || cache.block_stride != stride
        || cache.num_blocks.checked_mul(stride)
            .is_none_or(|bytes| !exact_buffer(&cache.bytes, dtype::U8, &[bytes]))
    {
        return Err("Native prefill CA page layout does not match the selected device artifact".into());
    }
    Ok(stride)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_strided_swa_span_tracks_all_supported_packed_rows() {
        let columns = layer0::PREFILL_SWA_PROJECTION_STRIDE;
        let split = columns - KV_HEAD_DIM;
        assert_eq!(swa_projection_view_bytes(0), None);
        assert_eq!(swa_projection_view_bytes(layer0::r11_prefill_capacity() + 1), None);
        for rows in [1, 16, 128, 512, 1024] {
            let span = swa_projection_view_bytes(rows).unwrap();
            assert_eq!(span + split * size_of::<u16>(), rows * columns * size_of::<u16>());
        }
    }

    use crate::decode40::prefill_batch_metadata::{
        prepare_prefill_batch, PrefillGeometry, PrefillSegment,
    };

    #[test]
    fn original_ca_stride_uses_padded_records_and_rejects_compact_cache() {
        let _device = crate::cudamem::fake::enter_device();
        let geo = layer0::Geo::from_json(include_str!("../../ds41f-model/tests/fixtures/config.json")).unwrap();
        for ratio in [1, 2] {
            let page = 128 / ratio;
            let original = PackedCache::for_rows_original_ca(&geo, ratio, page + 1).unwrap();
            let compact = PackedCache::for_rows(&geo, ratio, page + 1).unwrap();
            assert_eq!(checked_ca_stride(&original, page, true).unwrap(), ORIGINAL_CA_BLOCK_STRIDE);
            assert_eq!(checked_ca_stride(&compact, page, false).unwrap(), page * PACKED_KV_BYTES_PER_TOKEN);
            assert!(checked_ca_stride(&compact, page, true).is_err());
            assert!(checked_ca_stride(&original, page, false).is_err());
            assert!(checked_ca_stride(&original, 192, true).is_err());
            assert_eq!(original.kv_tensor().stride[0], ORIGINAL_CA_BLOCK_STRIDE as i64);
            assert_eq!(original.record(page - 1).end, page * PACKED_KV_BYTES_PER_TOKEN);
            assert_eq!(original.record(page).start, ORIGINAL_CA_BLOCK_STRIDE);
        }
        assert!(PackedCache::for_rows_original_ca(&geo, 4, 128).is_err());
    }

    #[test]
    fn validates_gather_padding_wraparound_and_pages() {
        let mut plan = LoadPlan {
            segments: vec![[-1, 0, 3, 0], [5, 126, 129, 3], [5, 0, 122, 6]],
            total_k: 128,
        };
        assert_eq!(
            checked_load(&plan, swa_ring()).unwrap(),
            LoadShape {
                segments: 3,
                rows: 128,
                min_blocks: 6
            }
        );
        assert!(checked_load(&plan, 128).is_err());
        plan.segments[2][3] = 5;
        assert!(checked_load(&plan, swa_ring()).is_err());
    }

    #[test]
    fn preserves_padded_compressor_rows_and_rejects_state_aliases() {
        let geometry = PrefillGeometry {
            page_rows: 128,
            page_count: 8,
            state_count: 8,
            swa_ring: 129,
            swa_window: 128,
            dense_ratios: &[1],
            sparse_ratios: &[2],
        };
        let segments = [
            PrefillSegment {
                tokens: 0..1,
                state_block: 5,
                swa_valid_start: 0,
                page_table: &[1],
            },
            PrefillSegment {
                tokens: 1..6,
                state_block: 1,
                swa_valid_start: 0,
                page_table: &[6],
            },
        ];
        let mut metadata = prepare_prefill_batch(&segments, &geometry).unwrap();
        assert_eq!(
            checked_compressor(&metadata).unwrap(),
            Some(vec![0, 1, 1, 1])
        );
        metadata.state_block_idx[1] = metadata.state_block_idx[0];
        assert!(checked_compressor(&metadata).is_err());
    }
}
