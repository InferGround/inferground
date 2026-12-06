//! Approved Pro native consumers. Source owners and exact dtypes are explicit.
//! The gather port follows pinned llama.cpp; wo_a follows the checkpoint's
//! inference/convert.py FP8 * UE8M0 -> FP32 -> BF16 conversion. Existing
//! quant_convert/native_layout primitives supply the scalar math and layout.

use super::{
    dequant_fp8_from_packed_sf, f32_to_bf16, pro_check_budget, DeviceBuf, NativeFp8Layout,
    ProCheckpoint, ProDeviceTensor, ProHostTensor, ProRank, Result,
};
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;
use std::thread::ThreadId;

/// A qualification context cannot migrate to another host thread. A caller
/// changing the selected CUDA device must restore it before the next call.
pub(super) struct ProOperatorOwner {
    pub(super) device: i32,
    thread: ThreadId,
    reserve: u64,
    _not_send: PhantomData<Rc<()>>,
}

impl ProOperatorOwner {
    pub(super) fn new(device: i32, reserve: u64) -> Result<Self> {
        ig_kernels::set_device(device)?;
        Ok(Self {
            device,
            thread: std::thread::current().id(),
            reserve,
            _not_send: PhantomData,
        })
    }
    pub(super) fn check(&self) -> Result<()> {
        if self.thread != std::thread::current().id() || ig_kernels::get_device() != self.device {
            return Err("Pro operator called outside its thread/device owner".into());
        }
        Ok(())
    }
    #[track_caller]
    pub(super) fn budget(&self, bytes: u64) -> Result<()> {
        self.check()?;
        // Inside the prefill block cache one driver read per scope suffices.
        let (free, _) = ig_kernels::device_pool::mem_info_scoped(self.device)?;
        if pro_check_budget(bytes, free as u64, self.reserve).is_ok() {
            return Ok(());
        }
        // The device block cache keeps freed temporaries by exact size across steps:
        // variable request shapes (chat traffic) fill the reserve's headroom with
        // blocks nothing reuses, and a fresh allocation then fails although the live
        // memory fits. Release the cache and read the driver again before refusing.
        let (hits, misses, cached) = ig_kernels::device_pool::stats();
        let released = ig_kernels::device_pool::trim(self.device);
        let (free, _) = ig_kernels::device_pool::mem_info_scoped(self.device)?;
        let caller = std::panic::Location::caller();
        eprintln!(
            "PRO_POOL_TRIM {{\"device\":{},\"bytes\":{bytes},\"released\":{released},\"cached\":{cached},\"hits\":{hits},\"misses\":{misses},\"free\":{free},\"caller\":\"{caller}\"}}",
            self.device
        );
        // Still short after the release: a refusal at startup; while serving, a
        // counted dip (the allocation itself still fails on a real OOM).
        super::pro_operator_budget(
            bytes, free as u64, self.reserve, super::pro_hbm_serving::serving(), &caller.to_string(),
        )
            .map_err(|error| format!("{error} (device block cache released {released} bytes; at {caller})").into())
    }
}

/// The shared cuBLASLt ABI's one process-wide workspace (`kWsBytes`).
pub(super) const LT_WORKSPACE_BYTES: u64 = 64 << 20;

/// What the shared cuBLASLt workspace still costs the budget: its full size
/// until the ABI's first plan allocates it, nothing once it is resident (later
/// plans add host bookkeeping only). The model load makes it resident
/// ([`ensure_lt_workspace`]), so a serving-time matmul budgets its own output
/// alone and never the workspace a second time.
pub(super) fn lt_workspace_budget() -> u64 {
    #[cfg(all(target_os = "linux", ig_dense_lt))]
    {
        if ig_kernels::dense_lt_abi::cache_bytes() >= LT_WORKSPACE_BYTES {
            return 0;
        }
    }
    LT_WORKSPACE_BYTES
}

/// Allocate the shared cuBLASLt workspace at load time, inside the load
/// budget, whether or not an earlier warm already did: the 1x384x7168 router
/// gate plan is one every Pro layer uses.
pub(super) fn ensure_lt_workspace(owner: &ProOperatorOwner) -> Result<()> {
    owner.budget(lt_workspace_budget())?;
    #[cfg(all(target_os = "linux", ig_dense_lt))]
    {
        ig_kernels::dense_lt_abi::bf16_warm(1, 384, 7168, 7168, 384)?;
        if lt_workspace_budget() != 0 {
            return Err("Pro cuBLASLt workspace is not resident after its warm".into());
        }
    }
    Ok(())
}

fn token_count(tokens: &[i32], vocab: usize) -> Result<u32> {
    if tokens.is_empty() {
        return Err("Pro gather qualification requires a nonempty token batch".into());
    }
    if tokens.iter().any(|id| *id < 0 || *id as usize >= vocab) {
        return Err("Pro token ID is outside the vocabulary".into());
    }
    u32::try_from(tokens.len()).map_err(|_| "Pro token batch exceeds u32".into())
}

/// Resident BF16 embedding, never a requantized Q8 container. Source files
/// outlive the device owner; all launches finish before transient input drops.
pub struct ProEmbedding {
    weight: ProDeviceTensor,
    owner: ProOperatorOwner,
    hidden: usize,
    vocab: usize,
    source: Arc<ProCheckpoint>,
}

impl ProEmbedding {
    pub fn load(
        source: Arc<ProCheckpoint>,
        rank: ProRank,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        let host = source.read(rank, "embed.weight")?;
        if !matches!(&host, ProHostTensor::Raw { spec, .. }
            if spec.format == super::ProTensorFormat::Bf16 && spec.shape == [129280, 7168])
        {
            return Err("Pro embedding source is not the official BF16 matrix".into());
        }
        if host
            .weight_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .any(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]) & 0x7f80 == 0x7f80)
        {
            return Err("Pro embedding source contains nonfinite BF16 values".into());
        }
        let owner = ProOperatorOwner::new(device, reserve)?;
        owner.budget(host.weight_bytes().len() as u64)?;
        let weight = host.upload()?;
        Ok(Self {
            weight,
            owner,
            hidden: 7168,
            vocab: 129280,
            source,
        })
    }
    pub fn resident_bytes(&self) -> usize {
        self.weight.weight.bytes()
    }
    pub fn source(&self) -> &Arc<ProCheckpoint> {
        &self.source
    }

    pub(super) unsafe fn enqueue_decode_residual(
        &self,
        output: &mut DeviceBuf,
        bf16: &mut DeviceBuf,
        tokens: &DeviceBuf,
        invalid: &mut DeviceBuf,
        rows: usize,
        stream: &ig_kernels::SideStream,
    ) -> Result<()> {
        self.owner.check()?;
        unsafe {
            ig_kernels::pro_native_ops::pro_decode_embedding_hc4_on(
                output, bf16, &self.weight.weight, tokens, invalid, rows, stream,
            )?;
        }
        Ok(())
    }

    pub fn gather(&self, tokens: &[i32]) -> Result<ProF32Activation> {
        self.owner.check()?;
        let count = token_count(tokens, self.vocab)?;
        let (output_bytes, _, input_bytes) = ig_kernels::pro_native_ops::pro_embedding_bytes(
            self.hidden as u32,
            self.vocab as u32,
            count,
        )?;
        self.owner.budget((output_bytes + input_bytes + 4) as u64)?;
        let mut input = DeviceBuf::alloc(input_bytes)?;
        let bytes: Vec<_> = tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        input.write(0, &bytes)?;
        let mut output = DeviceBuf::alloc(output_bytes)?;
        ig_kernels::pro_native_ops::pro_embed_bf16(
            &mut output,
            &self.weight.weight,
            &input,
            self.hidden as u32,
            self.vocab as u32,
            count,
        )?;
        Ok(ProF32Activation {
            data: output,
            rows: tokens.len(),
            cols: self.hidden,
            owner: ProOperatorOwner {
                device: self.owner.device,
                thread: self.owner.thread,
                reserve: self.owner.reserve,
                _not_send: PhantomData,
            },
        })
    }
}

pub struct ProF32Activation {
    pub(super) data: DeviceBuf,
    pub rows: usize,
    pub cols: usize,
    pub(super) owner: ProOperatorOwner,
}

impl ProF32Activation {
    pub fn buffer(&self) -> &DeviceBuf {
        &self.data
    }
    pub fn read_bits(&self) -> Result<Vec<u32>> {
        self.owner.check()?;
        let mut bytes = vec![0; self.data.bytes()];
        self.data.read(0, &mut bytes)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]))
            .collect())
    }
}

/// Explicit derived weights, kept separate from source-native tensor specs.
pub struct ProWoaBf16 {
    pub source_name: String,
    pub shape: [usize; 3],
    pub bytes: Vec<u8>,
    pub source_device_bytes: u64,
    pub source: Arc<ProCheckpoint>,
}

fn layout_to_bf16(layout: &NativeFp8Layout) -> Result<Vec<u8>> {
    let floats = dequant_fp8_from_packed_sf(
        &layout.weight,
        &layout.sf_packed,
        layout.rows,
        layout.cols,
        layout.gran_k,
    )?;
    let mut bytes = Vec::with_capacity(floats.len() * 2);
    for (index, value) in floats.into_iter().enumerate() {
        if !value.is_finite() {
            return Err(format!("Pro wo_a dequant produced a nonfinite value at {index}").into());
        }
        let bf16 = f32_to_bf16(value);
        if bf16 & 0x7f80 == 0x7f80 {
            return Err(format!("Pro wo_a BF16 conversion overflowed at {index}").into());
        }
        bytes.extend_from_slice(&bf16.to_le_bytes());
    }
    Ok(bytes)
}

impl ProWoaBf16 {
    pub fn derive(source: Arc<ProCheckpoint>, rank: ProRank, layer: usize) -> Result<Self> {
        if layer >= source.loaded_layers() {
            return Err("Pro wo_a layer is outside the loaded layers".into());
        }
        let name = format!("{}attn.wo_a.weight", crate::real::pro_native::layer_prefix(layer));
        let host = source.read(rank, &name)?;
        let ProHostTensor::Fp8(layout) = host else {
            return Err("Pro wo_a source is not native FP8".into());
        };
        if layout.rows != 16384
            || layout.cols != 4096
            || layout.gran_mn != 128
            || layout.gran_k != 128
        {
            return Err("Pro wo_a has unqualified source geometry".into());
        }
        let source_device_bytes = (layout.weight.len() + layout.sf_packed.len() * 4) as u64;
        let bytes = layout_to_bf16(&layout)?;
        Ok(Self {
            source_name: name,
            shape: [16, 1024, 4096],
            bytes,
            source_device_bytes,
            source,
        })
    }
    pub fn device_delta_bytes(&self) -> i64 {
        self.bytes.len() as i64 - self.source_device_bytes as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(scale: u8) -> NativeFp8Layout {
        NativeFp8Layout {
            name: "test.wo_a.weight".into(),
            rows: 128,
            cols: 128,
            gran_mn: 128,
            gran_k: 128,
            sf_k: 1,
            tma_mn: 128,
            packed_sf_k: 1,
            weight: vec![0x38; 128 * 128],
            sf_packed: super::super::pack_ue8m0_mn_major(&[scale], 128, 1, 128).unwrap(),
        }
    }

    #[test]
    fn gather_validates_actual_pro_ids_before_device_access() {
        assert_eq!(token_count(&[0, 129279, 0], 129280).unwrap(), 3);
        assert!(token_count(&[-1], 129280).is_err());
        assert!(token_count(&[129280], 129280).is_err());
        assert!(token_count(&[], 129280).is_err());
    }

    #[test]
    fn woa_conversion_preserves_signs_and_rounds_bf16_subnormal_ties() {
        let mut input = layout(127);
        input.weight[..6].copy_from_slice(&[0x38, 0xb8, 0, 0x80, 1, 0x7e]);
        let output = layout_to_bf16(&input).unwrap();
        let values: Vec<_> = output
            .as_chunks::<2>()
            .0
            .iter()
            .take(6)
            .map(|v| u16::from_le_bytes([v[0], v[1]]))
            .collect();
        assert_eq!(values, [0x3f80, 0xbf80, 0, 0x8000, 0x3b00, 0x43e0]);
        let mut input = layout(0);
        input.weight[..4].copy_from_slice(&[0x04, 0x0c, 0x84, 0x8c]);
        let output = layout_to_bf16(&input).unwrap();
        let values: Vec<_> = output
            .as_chunks::<2>()
            .0
            .iter()
            .take(4)
            .map(|v| u16::from_le_bytes([v[0], v[1]]))
            .collect();
        assert_eq!(values, [0, 2, 0x8000, 0x8002]);
    }

    #[test]
    fn woa_conversion_rejects_nonfinite_source_and_scale() {
        let mut input = layout(127);
        input.weight[7] = 0x7f;
        assert!(layout_to_bf16(&input).is_err());
        assert!(layout_to_bf16(&layout(255)).is_err());
        let mut input = layout(254);
        input.weight[7] = 0x7e;
        assert!(layout_to_bf16(&input).is_err());
    }
}

impl ProOperatorOwner {
    pub(super) fn child(&self) -> Self {
        Self {
            device: self.device,
            thread: self.thread,
            reserve: self.reserve,
            _not_send: PhantomData,
        }
    }
}

/// Explicit BF16 activation boundary. No F32 inputs are silently rounded.
pub struct ProBf16Activation {
    pub(super) data: DeviceBuf,
    pub rows: usize,
    pub cols: usize,
    pub(super) owner: ProOperatorOwner,
}

impl ProBf16Activation {
    pub fn upload(
        bytes: &[u8],
        rows: usize,
        cols: usize,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        let length = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(2))
            .ok_or("Pro BF16 activation size overflow")?;
        if rows == 0
            || cols == 0
            || bytes.len() != length
            || bytes
                .as_chunks::<2>()
                .0
                .iter()
                .any(|v| u16::from_le_bytes(*v) & 0x7f80 == 0x7f80)
        {
            return Err("Pro BF16 activation has invalid geometry or nonfinite values".into());
        }
        let owner = ProOperatorOwner::new(device, reserve)?;
        owner.budget(length as u64)?;
        let mut data = DeviceBuf::alloc(length)?;
        data.write(0, bytes)?;
        Ok(Self {
            data,
            rows,
            cols,
            owner,
        })
    }
    pub fn buffer(&self) -> &DeviceBuf {
        &self.data
    }
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        self.owner.check()?;
        let mut bytes = vec![0; self.data.bytes()];
        self.data.read(0, &mut bytes)?;
        Ok(bytes)
    }
}

impl ProF32Activation {
    /// Official BF16 linear output boundary, implemented by the existing
    /// round-to-nearest-even CUDA cast. Completes before either owner drops.
    pub fn round_bf16(&self) -> Result<ProBf16Activation> {
        self.owner.check()?;
        let elements = self
            .rows
            .checked_mul(self.cols)
            .ok_or("Pro BF16 cast overflow")?;
        let count = u32::try_from(elements)?;
        self.owner.budget((elements * 2) as u64)?;
        let mut data = DeviceBuf::alloc(elements * 2)?;
        let launch = ig_kernels::pack_bf16(&mut data, &self.data, count);
        let complete = ig_kernels::sync_unless_relaxed();
        launch?;
        complete?;
        Ok(ProBf16Activation {
            data,
            rows: self.rows,
            cols: self.cols,
            owner: self.owner.child(),
        })
    }
}

/// Source-native BF16 matrices or explicitly derived 16-bank wo_a weights.
/// The raw GEMM result is F32 accumulation; consumers select the declared
/// BF16 output boundary explicitly using round_bf16(). Router logits retain
/// F32, matching the reference's BF16 input/weight widening before F.linear.
pub struct ProBf16Matrix {
    weight: DeviceBuf,
    pub source_name: String,
    pub groups: usize,
    pub n: usize,
    pub k: usize,
    pub source: Arc<ProCheckpoint>,
    owner: ProOperatorOwner,
}

fn native_bf16_role(name: &str) -> bool {
    [
        ".attn.compressor.wgate.weight",
        ".attn.compressor.wkv.weight",
        ".attn.indexer.compressor.wgate.weight",
        ".attn.indexer.compressor.wkv.weight",
        ".attn.indexer.weights_proj.weight",
        ".ffn.gate.weight",
    ]
    .iter()
    .any(|suffix| crate::real::pro_native::is_layer_tensor(name) && name.ends_with(suffix))
}

/// Rows of one tile of the wide BF16 projection (`apply_wide_role`): each tile is one native
/// BF16-to-F32 matmul call (16-row cuBLASLt launches) that drains the per-thread stream.
pub(super) const WIDE_TILE_ROWS: usize = 128;

impl ProBf16Matrix {
    pub fn load(
        source: Arc<ProCheckpoint>,
        rank: ProRank,
        name: &str,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        if !native_bf16_role(name) {
            return Err("Pro BF16 matrix role was not approved for this consumer".into());
        }
        let host = source.read(rank, name)?;
        let ProHostTensor::Raw { spec, bytes } = host else {
            return Err("Pro BF16 matrix has a quantized source".into());
        };
        if spec.format != super::ProTensorFormat::Bf16
            || spec.shape.len() != 2
            || spec.shape[1] != 7168
            || bytes
                .as_chunks::<2>()
                .0
                .iter()
                .any(|v| u16::from_le_bytes(*v) & 0x7f80 == 0x7f80)
        {
            return Err("Pro BF16 matrix has invalid source dtype, shape or values".into());
        }
        Self::upload(
            source,
            name.to_string(),
            1,
            usize::try_from(spec.shape[0])?,
            usize::try_from(spec.shape[1])?,
            &bytes,
            device,
            reserve,
        )
    }
    pub fn from_woa(derived: &ProWoaBf16, device: i32, reserve: u64) -> Result<Self> {
        if derived.shape != [16, 1024, 4096] || derived.bytes.len() != 134217728 {
            return Err("Pro wo_a must contain exactly 16 BF16 banks".into());
        }
        Self::upload(
            Arc::clone(&derived.source),
            derived.source_name.clone(),
            16,
            1024,
            4096,
            &derived.bytes,
            device,
            reserve,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn upload(
        source: Arc<ProCheckpoint>,
        source_name: String,
        groups: usize,
        n: usize,
        k: usize,
        bytes: &[u8],
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        let shape = ig_kernels::pro_native_ops::ProBf16Geometry {
            m: 1,
            n: u32::try_from(n)?,
            k: u32::try_from(k)?,
            groups: u32::try_from(groups)?,
        };
        if bytes.len() != shape.bytes()?.2 {
            return Err("Pro BF16 weight byte count mismatch".into());
        }
        let owner = ProOperatorOwner::new(device, reserve)?;
        owner.budget(bytes.len() as u64)?;
        let mut weight = DeviceBuf::alloc(bytes.len())?;
        weight.write(0, bytes)?;
        Ok(Self {
            weight,
            source_name,
            groups,
            n,
            k,
            source,
            owner,
        })
    }
    pub fn buffer(&self) -> &DeviceBuf {
        &self.weight
    }
    pub fn apply(&self, input: &ProBf16Activation) -> Result<ProF32Activation> {
        self.apply_with_rows(input, false)
    }

    pub(super) fn apply_compressor_prefill(&self, input: &ProBf16Activation) -> Result<ProF32Activation> {
        self.apply_with_rows(input, true)
    }

    fn apply_with_rows(&self, input: &ProBf16Activation, compressor_prefill: bool) -> Result<ProF32Activation> {
        self.owner.check()?;
        input.owner.check()?;
        if input.cols != self.groups * self.k || input.owner.device != self.owner.device {
            return Err("Pro BF16 matmul input shape/device does not match its matrix".into());
        }
        let shape = ig_kernels::pro_native_ops::ProBf16Geometry {
            m: u32::try_from(input.rows)?,
            n: u32::try_from(self.n)?,
            k: u32::try_from(self.k)?,
            groups: u32::try_from(self.groups)?,
        };
        let bytes = if compressor_prefill { shape.compressor_prefill_bytes()? } else { shape.bytes()? }.0;
        // The C ABI's one 64 MiB workspace counts only until it is resident.
        self.owner.budget(bytes as u64 + lt_workspace_budget())?;
        let mut data = DeviceBuf::alloc(bytes)?;
        if compressor_prefill {
            ig_kernels::pro_native_ops::pro_bf16_compressor_gemm(&mut data, &input.data, &self.weight, shape)?;
        } else {
            ig_kernels::pro_native_ops::pro_bf16_gemm(&mut data, &input.data, &self.weight, shape)?;
        }
        Ok(ProF32Activation {
            data,
            rows: input.rows,
            cols: self.groups * self.n,
            owner: self.owner.child(),
        })
    }

    pub(super) fn apply_wide_ffn_gate(&self, input: &ProBf16Activation) -> Result<ProF32Activation> {
        use super::pro_f32_ops::{big_packed_rows, PRO_WIDE_PACKED_FFN_ROWS};
        // 256 / 512 rows too (whole 128-row tiles), and the 2048 / 4096 / 8192-row varlen blocks.
        let rows = if matches!(input.rows, 256 | 512) || big_packed_rows(input.rows) { input.rows } else { PRO_WIDE_PACKED_FFN_ROWS };
        self.apply_wide_role(input, 384, ".ffn.gate.weight", rows)
    }

    pub(super) fn apply_wide_c4_head_weights(&self, input: &ProBf16Activation) -> Result<ProF32Activation> {
        use crate::pro_schedule::WIDE_PACKED_BF16_PREFILL_ROWS;
        // 256 / 512 rows too (whole 128-row tiles), and the 2048 / 4096 / 8192-row varlen blocks.
        let rows = if matches!(input.rows, 256 | 512) || super::pro_f32_ops::big_packed_rows(input.rows) {
            input.rows
        } else {
            WIDE_PACKED_BF16_PREFILL_ROWS
        };
        self.apply_wide_role(input, 64, ".attn.indexer.weights_proj.weight", rows)
    }

    fn apply_wide_role(
        &self, input: &ProBf16Activation, out_cols: usize, role: &str, rows: usize,
    ) -> Result<ProF32Activation> {
        self.owner.check()?;
        input.owner.check()?;
        if (self.groups, self.n, self.k) != (1, out_cols, 7168)
            || !self.source_name.ends_with(role)
            || input.rows != rows || input.cols != self.k
            || input.buffer().bytes() != input.rows * self.k * 2
            || input.buffer().device() != self.owner.device || input.buffer().is_pinned()
        {
            return Err("Pro wide BF16 projection geometry or source differs".into());
        }
        const TILE: usize = WIDE_TILE_ROWS;
        let shape = ig_kernels::pro_native_ops::ProBf16Geometry { m: TILE as u32, n: out_cols as u32, k: 7168, groups: 1 };
        let (tile_output, tile_input, _) = shape.bytes()?;
        let output_bytes = input.rows * self.n * 4;
        self.owner.budget(output_bytes as u64 + lt_workspace_budget())?;
        let data = DeviceBuf::alloc(output_bytes)?;
        for tile in 0..input.rows / TILE {
            // The owning input and output allocations outlive the tile's
            // synchronous native BF16-to-F32 matmul call.
            let view = DeviceBuf::from_dev_ptr(input.buffer().ptr_at(tile * tile_input) as *mut _, tile_input);
            let mut output = DeviceBuf::from_dev_ptr(data.ptr_at(tile * tile_output) as *mut _, tile_output);
            ig_kernels::pro_native_ops::pro_bf16_gemm(&mut output, &view, &self.weight, shape)?;
        }
        Ok(ProF32Activation { data, rows: input.rows, cols: self.n, owner: self.owner.child() })
    }
}

#[cfg(test)]
mod bf16_role_tests {
    use super::*;
    #[test]
    fn native_matrix_role_refuses_head_embedding_norm_and_fp8() {
        for role in [
            "layers.0.ffn.gate.weight",
            "layers.2.attn.indexer.weights_proj.weight",
            "layers.4.attn.compressor.wkv.weight",
        ] {
            assert!(native_bf16_role(role));
        }
        for role in [
            "head.weight",
            "embed.weight",
            "layers.0.attn_norm.weight",
            "layers.0.attn.wq_a.weight",
            "mtp.layers.0.ffn.gate.weight",
        ] {
            assert!(!native_bf16_role(role));
        }
    }
}

/// A source-independent host witness for qualification. Production uses the
/// resident CUDA producer; this function never replaces a device operation.
pub struct ProFp8Reference {
    pub activation: Vec<u8>,
    pub packed_scales: Vec<u8>,
    pub raw_scales: Vec<u8>,
}

pub fn pro_fp8_reference(
    input: &[u16],
    groups: usize,
    rows: usize,
    cols: usize,
) -> Result<ProFp8Reference> {
    let shape = ig_kernels::pro_fp8_quant::ProFp8QuantGeometry {
        groups: u32::try_from(groups)?,
        rows: u32::try_from(rows)?,
        cols: u32::try_from(cols)?,
    };
    let (count, _, _) = shape.bytes()?;
    if input.len() != count || input.iter().any(|v| v & 0x7f80 == 0x7f80) {
        return Err("Pro FP8 reference input has wrong length or nonfinite BF16".into());
    }
    let mut activation = vec![0u8; count];
    let sf_k = cols / 128;
    let mut raw_scales = vec![0u8; groups * rows * sf_k];
    let mut packed_scales = Vec::new();
    for group in 0..groups {
        for row in 0..rows {
            for block in 0..sf_k {
                let start = ((group * rows + row) * cols) + block * 128;
                let maximum = input[start..start + 128]
                    .iter()
                    .map(|v| f32::from_bits((*v as u32) << 16).abs())
                    .fold(1e-4f32, f32::max);
                // Official kernel.py fast_round_scale is a FP32 multiplication
                // by the rounded reciprocal, followed by exponent/mantissa ceil.
                let target = maximum * (1.0f32 / 448.0f32);
                let bits = target.to_bits();
                let exponent =
                    (((bits >> 23) & 255) + u32::from(bits & 0x7fffff != 0)).clamp(1, 254) as u8;
                let scale = f32::from_bits((exponent as u32) << 23);
                raw_scales[(group * rows + row) * sf_k + block] = exponent;
                for col in 0..128 {
                    let value = f32::from_bits((input[start + col] as u32) << 16) / scale;
                    activation[start + col] = super::f32_to_e4m3(value);
                }
            }
        }
        let start = group * rows * sf_k;
        let packed =
            super::pack_ue8m0_mn_major(&raw_scales[start..start + rows * sf_k], rows, sf_k, 1)?;
        packed_scales.extend(super::packed_sf_bytes(&packed));
    }
    Ok(ProFp8Reference {
        activation,
        packed_scales,
        raw_scales,
    })
}

pub struct ProFp8Activation {
    pub(super) data: DeviceBuf,
    pub(super) scales: DeviceBuf,
    pub groups: usize,
    pub rows: usize,
    pub cols: usize,
    pub(super) owner: ProOperatorOwner,
}
/// R3 FP4 stage A: packed MXFP4 activations `[rows, cols / 2]` with one UE8M0 scale per row
/// and 32 columns (MN-major packed words `[cols / 128][align4(rows)]`).
pub struct ProFp4Activation {
    pub(super) data: DeviceBuf,
    pub(super) scales: DeviceBuf,
    pub rows: usize,
    pub cols: usize,
    pub(super) owner: ProOperatorOwner,
}
impl ProBf16Activation {
    /// R3 FP4 stage A: enqueue the MXFP4 quantization on the per-thread stream.
    pub(in crate::real) fn quantize_fp4(&self) -> Result<ProFp4Activation> {
        self.owner.check()?;
        if self.cols % 128 != 0 || self.data.bytes() < self.rows * self.cols * 2 {
            return Err("Pro FP4 activation needs whole 128-column BF16 rows".into());
        }
        crate::real::pro_r3_fp4::check_quant_kernel()?;
        let (code_bytes, scale_bytes) = ig_kernels::pro_r3_fp4_quant::bytes(self.rows, self.cols);
        self.owner.budget((code_bytes + scale_bytes) as u64)?;
        let mut data = DeviceBuf::alloc(code_bytes)?;
        let mut scales = DeviceBuf::alloc(scale_bytes)?;
        unsafe {
            ig_kernels::pro_r3_fp4_quant::enqueue(
                &self.data, &mut data, &mut scales, self.rows, self.cols, crate::real::pro_megamoe_abi::pt_stream(),
            )?;
        }
        Ok(ProFp4Activation { data, scales, rows: self.rows, cols: self.cols, owner: self.owner.child() })
    }

    /// Interpret explicitly staged [groups*rows,cols] BF16 as [groups,rows,cols].
    pub fn quantize_fp8(&self, groups: usize, rows: usize) -> Result<ProFp8Activation> {
        self.owner.check()?;
        if groups.checked_mul(rows) != Some(self.rows) {
            return Err("Pro FP8 grouped activation view does not cover the BF16 rows".into());
        }
        let shape = ig_kernels::pro_fp8_quant::ProFp8QuantGeometry {
            groups: u32::try_from(groups)?,
            rows: u32::try_from(rows)?,
            cols: u32::try_from(self.cols)?,
        };
        let (act_bytes, scale_bytes, _) = shape.bytes()?;
        self.owner.budget((act_bytes + scale_bytes + 4) as u64)?;
        let mut data = DeviceBuf::alloc(act_bytes)?;
        let mut scales = DeviceBuf::alloc(scale_bytes)?;
        ig_kernels::pro_fp8_quant::quantize(&mut data, &mut scales, &self.data, shape)?;
        // R3 FP4 activation simulation (measurement only): full prefill GEMM inputs.
        if groups == 1 && rows == 8192 && crate::real::pro_r3_fp4_sim::act_active() {
            unsafe { crate::real::pro_r3_fp4_sim::simulate_activation(&mut data, &mut scales, rows, self.cols)? };
        }
        Ok(ProFp8Activation {
            data,
            scales,
            groups,
            rows,
            cols: self.cols,
            owner: self.owner.child(),
        })
    }
}
impl ProFp8Activation {
    pub fn buffer(&self) -> &DeviceBuf {
        &self.data
    }
    pub fn scales(&self) -> &DeviceBuf {
        &self.scales
    }
    pub fn read_proof(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        self.owner.check()?;
        let mut act = vec![0u8; self.data.bytes()];
        let mut sf = vec![0u8; self.scales.bytes()];
        self.data.read(0, &mut act)?;
        self.scales.read(0, &mut sf)?;
        Ok((act, sf))
    }
}

#[cfg(test)]
mod fp8_producer_tests {
    use super::*;
    #[test]
    fn pro_floor_signed_zero_and_lane_local_scale_are_distinguished() {
        let mut zero = vec![0u16; 128];
        zero[1] = 0x8000;
        zero[2] = 1;
        let result = pro_fp8_reference(&zero, 1, 1, 128).unwrap();
        assert_eq!(result.raw_scales, [105]);
        assert_eq!(result.activation[1], 0x80);
        assert_eq!(result.activation[2], 0);
        let legacy = super::super::quantize_fp8_act_gran(&vec![0.0; 128], 1, 128, 1, 128).unwrap();
        assert_eq!(legacy.sf, [127]);
        assert_ne!(result.raw_scales, legacy.sf);
        let mut input = vec![0u16; 256];
        input[0] = f32_to_bf16(1.0);
        input[128] = f32_to_bf16(64.0);
        let result = pro_fp8_reference(&input, 1, 2, 128).unwrap();
        assert_eq!(result.raw_scales, [119, 125]);
        assert_eq!(result.packed_scales[0], 119);
        assert_eq!(result.packed_scales[4], 125);
        assert_eq!(result.packed_scales.len(), 16);
    }
    #[test]
    fn pro_reference_refuses_nonfinite_and_wrong_group_length() {
        for value in [0x7f80u16, 0xff80, 0x7fc1, 0xffa0] {
            let mut input = vec![0; 128];
            input[0] = value;
            assert!(pro_fp8_reference(&input, 1, 1, 128).is_err());
        }
        assert!(pro_fp8_reference(&[0; 128], 2, 1, 128).is_err());
        assert!(pro_fp8_reference(&[0; 128], 1, 1, 127).is_err());
    }
}

impl ProBf16Activation {
    /// Rows `rows` of this activation as a non-owning view (varlen 2048's 1024-row pieces).
    /// The caller keeps `self` alive while the view is in use.
    pub(in crate::real) fn row_view(&self, rows: std::ops::Range<usize>) -> Result<ProBf16Activation> {
        self.owner.check()?;
        let row_bytes = self.cols * 2;
        if rows.is_empty() || rows.end > self.rows || self.data.bytes() < self.rows * row_bytes || self.data.is_pinned() {
            return Err("Pro BF16 row view extent differs".into());
        }
        Ok(ProBf16Activation {
            data: DeviceBuf::from_dev_ptr(self.data.ptr_at(rows.start * row_bytes).cast_mut(), rows.len() * row_bytes),
            rows: rows.len(),
            cols: self.cols,
            owner: self.owner.child(),
        })
    }

    /// Exact resident widening, with an explicit completed stream boundary.
    pub fn widen_f32(&self) -> Result<ProF32Activation> {
        self.owner.check()?;
        let elements = self
            .rows
            .checked_mul(self.cols)
            .ok_or("Pro widening geometry overflow")?;
        self.owner.budget(
            (elements
                .checked_mul(4)
                .ok_or("Pro widening byte count overflow")?) as u64,
        )?;
        let mut data = DeviceBuf::alloc(elements * 4)?;
        let cast = ig_kernels::unpack_bf16(&mut data, &self.data, u32::try_from(elements)?);
        let done = ig_kernels::sync_unless_relaxed();
        cast?;
        done?;
        Ok(ProF32Activation {
            data,
            rows: self.rows,
            cols: self.cols,
            owner: self.owner.child(),
        })
    }
}

impl ProF32Activation {
    /// Explicit finite F32 input boundary for qualification/control values.
    pub fn upload(
        bytes: &[u8],
        rows: usize,
        cols: usize,
        device: i32,
        reserve: u64,
    ) -> Result<Self> {
        let length = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(4))
            .ok_or("Pro F32 activation size overflow")?;
        if rows == 0
            || cols == 0
            || bytes.len() != length
            || bytes
                .as_chunks::<4>()
                .0
                .iter()
                .any(|b| u32::from_le_bytes(*b) & 0x7f800000 == 0x7f800000)
        {
            return Err("Pro F32 activation has invalid geometry or nonfinite values".into());
        }
        let owner = ProOperatorOwner::new(device, reserve)?;
        owner.budget(length as u64)?;
        let mut data = DeviceBuf::alloc(length)?;
        data.write(0, bytes)?;
        Ok(Self {
            data,
            rows,
            cols,
            owner,
        })
    }
}

#[cfg(test)]
mod f32_activation_boundary_tests {
    use super::*;
    #[test]
    fn f32_boundary_refuses_before_cuda() {
        for bits in [0x7f800000u32, 0xff800000, 0x7fc00001] {
            assert!(ProF32Activation::upload(&bits.to_le_bytes(), 1, 1, 0, 0).is_err());
        }
        assert!(ProF32Activation::upload(&[], 0, 1, 0, 0).is_err());
        assert!(ProF32Activation::upload(&[0; 3], 1, 1, 0, 0).is_err());
        assert!(ProF32Activation::upload(&[0; 4], usize::MAX, 2, 0, 0).is_err());
    }
}

/// R2 E-6 (`IG_PRO_PREFILL_ASYNC=1`): full prefill launches without per-op
/// host drains. Inside the prefill step's `device_pool::relaxed` scope the
/// temporaries these drains protected are recycled in stream order and the
/// persistent device scratch is rewritten in stream order (`cudaMemcpyAsync`),
/// so the step drains once at its end; launch errors surface there. Outside a
/// relaxed scope this still drains.
pub(crate) fn prefill_async() -> bool {
    static ASYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASYNC.get_or_init(|| std::env::var("IG_PRO_PREFILL_ASYNC").as_deref() == Ok("1"))
}

/// Measurement switch `IG_PRO_R3_IDLE_PROBE_US` (unset: nothing happens): once per full
/// prefill layer, wait for the rank's queued kernels and then keep the GPU idle for that many
/// microseconds (0: the drain alone). The step-time difference between two settings tells how
/// much of an idle gap turns into wall time under the 1000 W cap: 200 us per layer (12.2 ms per
/// step) made the prefill step 8.0 ms longer, so about two thirds of a gap is wall time.
pub(crate) fn idle_probe() -> ig_kernels::Result {
    static MICROS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let Some(micros) = *MICROS.get_or_init(|| {
        std::env::var("IG_PRO_R3_IDLE_PROBE_US").ok().and_then(|v| v.parse().ok())
    }) else {
        return Ok(());
    };
    ig_kernels::sync_per_thread()?;
    let until = std::time::Instant::now() + std::time::Duration::from_micros(micros);
    while std::time::Instant::now() < until {
        std::hint::spin_loop();
    }
    Ok(())
}

/// R3 9.33 (`DS_PRO_R3_PREFILL_NO_DRAIN=1`, default off): the full prefill layer keeps its
/// launches queued; the bridges read the same variable. Drains that only kept a source alive
/// for a queued copy become relaxed (the sources go back to the stream-ordered pool).
pub(crate) fn prefill_no_drain() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_PRO_R3_PREFILL_NO_DRAIN").as_deref() == Ok("1"))
}

/// The per-op drain of the full prefill path (see [`prefill_async`]).
#[track_caller]
pub(crate) fn prefill_drain() -> ig_kernels::Result {
    if prefill_async() {
        ig_kernels::sync_unless_relaxed()
    } else {
        ig_kernels::sync_per_thread()
    }
}
