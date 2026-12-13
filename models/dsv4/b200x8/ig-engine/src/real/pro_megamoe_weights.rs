//! Ownership adapter for the native Pro MegaMoE weight transform.
//!
//! Place next to pro_native.rs and import the native MegaMoE launcher ABI
//! as pro_megamoe_abi. Resolve the CUDA weight functions from the pinned bridge DSO.
use super::pro_ops::ProOperatorOwner;
use super::pro_megamoe_abi::{
    checked, pt_stream, ErrorFn, Library, Tensor, Weights, FP8_E4M3, I32, I8, W4A4, W4A8,
};
use super::pro_megamoe_runtime::FULL_PREFILL_ROWS;
use super::{ProBf16Activation, ProDeviceExpertLayer, ProDeviceTensor, ProFp8Activation, Result};
use ig_kernels::DeviceBuf;
use std::{ffi::c_void, rc::Rc};

const SCRATCH_BYTES: usize = 24_084_480;
const LOCAL: usize = 48;
const HIDDEN: usize = 7168;
const INTERMEDIATE: usize = 3072;
const GATE_ROWS: usize = 2 * INTERMEDIATE;
const GATE_PACK: usize = HIDDEN / 128;
const DOWN_PACK: usize = INTERMEDIATE / 128;
const GATE_SCALE: usize = GATE_ROWS * GATE_PACK * 4;
const DOWN_SCALE: usize = HIDDEN * DOWN_PACK * 4;
/// One routed expert of a layer: FP4 gate/up and down weights with their scales.
pub(super) const SLOT_BYTES: usize = GATE_ROWS * HIDDEN / 2 + GATE_SCALE + HIDDEN * INTERMEDIATE / 2 + DOWN_SCALE;

#[repr(C)]
#[derive(Clone, Copy)]
struct Buffer {
    data: *mut c_void,
    bytes: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct RoutedStorage {
    gate_up: Buffer,
    gate_up_scale: Buffer,
    down: Buffer,
    down_scale: Buffer,
}
#[repr(C)]
struct SharedSource {
    gate: Buffer,
    gate_scale: Buffer,
    up: Buffer,
    up_scale: Buffer,
    down_scale: Buffer,
}
#[repr(C)]
struct SharedDestination {
    gate_up: Buffer,
    gate_up_scale: Buffer,
    down_scale: Buffer,
}

type ScratchFn = unsafe extern "C" fn() -> u64;
type RepackFn = unsafe extern "C" fn(i32, i32, *const RoutedStorage, Buffer, *mut c_void) -> i32;
type PackSharedFn =
    unsafe extern "C" fn(i32, *const SharedSource, *const SharedDestination, *mut c_void) -> i32;
type RequantFn = unsafe extern "C" fn(i32, i32, i32, Buffer, Buffer, *mut c_void) -> i32;
type ConvertL1Fn = unsafe extern "C" fn(i32, i32, *const RoutedStorage, *mut c_void) -> i32;
type UnpackSharedFn = unsafe extern "C" fn(i32, Buffer, Buffer, *mut c_void) -> i32;

pub(super) struct WeightApi {
    scratch: ScratchFn,
    repack: RepackFn,
    pack_shared: PackSharedFn,
    error: ErrorFn,
    requant: RequantFn,
    requant_error: ErrorFn,
    // R3 hybrid prefill (optional exports of newer bridges).
    convert_l1: Option<ConvertL1Fn>,
    unpack_shared: Option<UnpackSharedFn>,
}
impl WeightApi {
    pub(super) fn load(library: &Library) -> Result<Self> {
        // Each signature matches native-megamoe-weights.h.
        let api = unsafe {
            Self {
                scratch: library.symbol(c"ds_mm_routed_weight_scratch_bytes")?,
                repack: library.symbol(c"ds_mm_repack_routed_weights")?,
                pack_shared: library.symbol(c"ds_mm_pack_shared_a8_weights")?,
                error: library.symbol(c"ds_mm_weight_last_error")?,
                requant: library.symbol(c"ds_mm_requant_shared_fp8")?,
                requant_error: library.symbol(c"ds_mm_shared_requant_last_error")?,
                convert_l1: library.symbol(c"ds_mm_convert_routed_l1").ok(),
                unpack_shared: library.symbol(c"ds_mm_unpack_shared_gate_up").ok(),
            }
        };
        if unsafe { (api.scratch)() } != SCRATCH_BYTES as u64 {
            return Err("MegaMoE weight scratch ABI differs".into());
        }
        Ok(api)
    }
}

impl WeightApi {
    pub(super) fn supports_hybrid(&self) -> bool {
        self.convert_l1.is_some() && self.unpack_shared.is_some()
    }

    pub(super) fn l1_converter(&self) -> Option<ProMegaMoeL1Converter> {
        self.convert_l1.map(|convert| ProMegaMoeL1Converter { convert, error: self.error })
    }
}

/// Same maps as native-megamoe-weights-layout.h: the canonical [gate | up] row of a mode row.
fn gate_up_source(row: usize, half: usize, mode: ProMegaMoeMode) -> usize {
    match mode {
        ProMegaMoeMode::W4A8 => {
            let lane = row % 16;
            row / 16 * 8 + lane % 8 + (lane / 8) * half
        }
        ProMegaMoeMode::W4A4 => {
            let lane = row % 32;
            let quarter = lane / 8;
            row / 32 * 16 + 2 * (lane % 8) + quarter / 2 + (quarter % 2) * half
        }
    }
}

fn utccp_source(row: usize) -> usize {
    let lane = row % 128;
    row - lane + (lane % 4) * 32 + lane / 4
}

/// R3 hybrid startup self-check: expert 0's gate/up weight and scale bytes in the W4A4 layout,
/// computed on the CPU from its W4A8 bytes (as read by `read_expert0`).
pub(super) fn expected_w4a4_expert0(w4a8: &[u8]) -> Result<Vec<u8>> {
    let (row_bytes, weight_bytes) = (HIDDEN / 2, GATE_ROWS * HIDDEN / 2);
    if w4a8.len() != weight_bytes + GATE_SCALE {
        return Err("R3 hybrid self-check input differs from one expert".into());
    }
    let mut row_of = vec![0usize; GATE_ROWS];
    let mut word_of = vec![0usize; GATE_ROWS];
    for p in 0..GATE_ROWS {
        row_of[gate_up_source(p, INTERMEDIATE, ProMegaMoeMode::W4A8)] = p;
        word_of[gate_up_source(utccp_source(p), INTERMEDIATE, ProMegaMoeMode::W4A8)] = p;
    }
    let mut out = vec![0u8; w4a8.len()];
    for r in 0..GATE_ROWS {
        let src = row_of[gate_up_source(r, INTERMEDIATE, ProMegaMoeMode::W4A4)];
        out[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&w4a8[src * row_bytes..(src + 1) * row_bytes]);
    }
    let (scales_in, scales_out) = (&w4a8[weight_bytes..], &mut out[weight_bytes..]);
    for plane in 0..GATE_PACK {
        for j in 0..GATE_ROWS {
            let src = word_of[gate_up_source(utccp_source(j), INTERMEDIATE, ProMegaMoeMode::W4A4)];
            let (d, s) = (4 * (plane * GATE_ROWS + j), 4 * (plane * GATE_ROWS + src));
            scales_out[d..d + 4].copy_from_slice(&scales_in[s..s + 4]);
        }
    }
    Ok(out)
}

/// The bridge's in-place gate/up layout conversion (R3 hybrid prefill).
#[derive(Clone, Copy)]
pub(super) struct ProMegaMoeL1Converter {
    convert: ConvertL1Fn,
    error: ErrorFn,
}

/// R3 hybrid prefill: one layer's resident routed storage, kept by the runtime to convert the
/// gate/up layout between W4A8 (decode) and W4A4 (prefill) in place. The pointers borrow the
/// layer's owners, which live as long as the model.
#[derive(Clone, Copy)]
pub(super) struct ProMegaMoeL1Handle {
    storage: RoutedStorage,
    device: i32,
}
impl ProMegaMoeL1Handle {
    /// # Safety
    /// No work that reads this layer may be pending or run concurrently on any stream.
    pub(super) unsafe fn convert(&self, converter: &ProMegaMoeL1Converter, to: ProMegaMoeMode, stream: *mut c_void) -> Result<()> {
        let status = unsafe { (converter.convert)(to.abi(), self.device, &self.storage, stream) };
        checked(status, converter.error, "routed L1 layout conversion")
    }

    /// The faster conversion (`ig_kernels::pro_layout_switch`): same bytes as [`Self::convert`].
    ///
    /// # Safety
    /// As [`Self::convert`].
    pub(super) unsafe fn convert_fast(&self, to: ProMegaMoeMode, stream: *mut c_void) -> Result<()> {
        let (weights, scales) = (self.storage.gate_up, self.storage.gate_up_scale);
        unsafe {
            ig_kernels::pro_layout_switch::enqueue_l1(
                weights.data, weights.bytes, scales.data, scales.bytes, LOCAL as u32, to == ProMegaMoeMode::W4A4, stream,
            )?;
        }
        Ok(())
    }
}

fn shared_quant_bytes(rows: usize, cols: usize) -> Result<(usize, usize)> {
    if !matches!(cols, HIDDEN | INTERMEDIATE) {
        return Err("Pinned SGLang shared quantizer requires hidden or SwiGLU columns".into());
    }
    if rows == FULL_PREFILL_ROWS {
        // The pinned writer packs four K=128 scales per I32, MN-major.
        // For M8192 its padded MN stride is exactly M8192.
        return Ok((rows * cols, rows * (cols / 512) * 4));
    }
    let (codes, scales, _) = (ig_kernels::pro_fp8_quant::ProFp8QuantGeometry {
        groups: 1,
        rows: u32::try_from(rows)?,
        cols: cols as u32,
    }).bytes()?;
    Ok((codes, scales))
}

type SharedConfigure = unsafe extern "C" fn(i32) -> i32;
type SharedGemm = unsafe extern "C" fn(i32, *const Tensor, *mut c_void) -> i32;
pub(super) type SharedBf16Add = unsafe extern "C" fn(i32, *const Tensor, *const Tensor, *mut c_void) -> i32;
type SharedClamp = unsafe extern "C" fn(*const c_void, *mut c_void, u32, *mut c_void) -> i32;
type SharedQuant =
    unsafe extern "C" fn(*const c_void, *mut c_void, *mut c_void, u32, u32, *mut c_void) -> i32;

#[derive(Clone)]
pub(super) struct ProSharedOps {
    configure: SharedConfigure,
    configure_keep_pdl: Option<SharedConfigure>,
    gemm: SharedGemm,
    woa32: Option<SharedGemm>,
    error: ErrorFn,
    clamp: SharedClamp,
    quant: SharedQuant,
    _library: Rc<Library>,
}

impl ProSharedOps {
    pub(super) fn load(library: Rc<Library>) -> Result<Self> {
        Ok(Self {
            configure: unsafe { library.symbol(c"ds_mm_shared_configure")? },
            configure_keep_pdl: unsafe { library.symbol(c"ds_mm_shared_configure_keep_pdl").ok() },
            gemm: unsafe { library.symbol(c"ds_mm_shared_gemm")? },
            woa32: unsafe { library.symbol(c"ds_mm_woa32_einsum").ok() },
            error: unsafe { library.symbol(c"ds_mm_last_error")? },
            clamp: unsafe { library.symbol(c"ds_mm_shared_clamp")? },
            quant: unsafe { library.symbol(c"ds_mm_shared_quant")? },
            _library: library,
        })
    }

    pub(super) fn configure(&self, device: i32) -> Result<()> {
        let status = unsafe { (self.configure)(device) };
        checked(status, self.error, "pinned shared DeepGEMM configuration")
    }

    /// R3 hybrid prefill: as `configure`, but leaves the DeepGEMM PDL default unchanged.
    pub(super) fn configure_keep_pdl(&self, device: i32) -> Result<()> {
        let configure = self.configure_keep_pdl.ok_or("MegaMoE bridge lacks ds_mm_shared_configure_keep_pdl")?;
        checked(unsafe { configure(device) }, self.error, "pinned shared DeepGEMM configuration")
    }

    pub(super) fn gemm(&self, device: i32, operands: &[Tensor; 5]) -> Result<()> {
        let status = unsafe { (self.gemm)(device, operands.as_ptr(), pt_stream()) };
        sync_shared("FP8 GEMM")?;
        checked(status, self.error, "pinned shared FP8 GEMM")
    }

    pub(super) fn has_woa32(&self) -> bool {
        self.woa32.is_some()
    }

    /// R3 9.25: full prefill WoA recipe (1,1,32), enqueued on `stream` (operands a, a_sf, b,
    /// b_sf, d; the bridge checks every layout).
    ///
    /// # Safety
    /// The operands stay live until `stream` has executed the launch.
    pub(super) unsafe fn enqueue_woa32(&self, device: i32, operands: &[Tensor; 5], stream: *mut c_void) -> Result<()> {
        let woa32 = self.woa32.ok_or("MegaMoE bridge lacks ds_mm_woa32_einsum")?;
        checked(unsafe { woa32(device, operands.as_ptr(), stream) }, self.error, "WoA per-32 einsum")
    }

    pub(super) fn graph_add(&self) -> Result<SharedBf16Add> {
        // Resolve outside capture. Existing CPU bridge receipts can still
        // use the eager path without this graph-only symbol.
        unsafe { self._library.symbol(c"ds_mm_shared_bf16_add_b32") }
    }

    pub(super) unsafe fn enqueue_gemm(
        &self, device: i32, operands: &[Tensor; 5], stream: *mut c_void,
    ) -> Result<()> {
        let rows = usize::try_from(operands[0].sizes[0])?;
        if stream.is_null() || !(rows == FULL_PREFILL_ROWS || crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows)) {
            return Err("Pinned shared FP8 GEMM requires resident decode bucket or M8192 and an explicit stream".into());
        }
        let status = unsafe { (self.gemm)(device, operands.as_ptr(), stream) };
        checked(status, self.error, "pinned shared FP8 graph GEMM")
    }

    // The caller owns input, output and the stream through the last read.
    pub(super) unsafe fn enqueue_quant(
        &self, device: i32, input: &DeviceBuf, output: &mut ProFp8Activation,
        stream: *mut c_void,
    ) -> Result<()> {
        output.owner.check()?;
        let (rows, cols) = (output.rows, output.cols);
        if stream.is_null() || !matches!(cols, HIDDEN | INTERMEDIATE)
            || output.groups != 1 || !(rows == FULL_PREFILL_ROWS || crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows)) || output.owner.device != device
        {
            return Err("Pinned shared FP8 graph quantizer owner or shape differs".into());
        }
        let (bytes, scale_bytes) = shared_quant_bytes(rows, cols)?;
        buffer(input, bytes * 2, device)?;
        buffer(&output.data, bytes, device)?;
        buffer(&output.scales, scale_bytes, device)?;
        let status = unsafe {
            (self.quant)(input.ptr(), output.data.ptr_mut(), output.scales.ptr_mut(),
                         rows as u32, cols as u32, stream)
        };
        shared_cuda_status(status, "resident FP8 quantization")
    }

    pub(super) unsafe fn enqueue_clamp(
        &self, device: i32, input: &DeviceBuf, output: &mut DeviceBuf,
        rows: usize, stream: *mut c_void,
    ) -> Result<()> {
        if stream.is_null() || !(rows == FULL_PREFILL_ROWS || crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows)) {
            return Err("Pinned shared SwiGLU requires resident decode bucket or M8192 and an explicit stream".into());
        }
        buffer(input, rows * GATE_ROWS * 2, device)?;
        buffer(output, rows * INTERMEDIATE * 2, device)?;
        let status = unsafe { (self.clamp)(input.ptr(), output.ptr_mut(), rows as u32, stream) };
        shared_cuda_status(status, "resident SwiGLU clamp")
    }

    pub(super) unsafe fn enqueue_graph_add(
        &self, add: SharedBf16Add, device: i32, routed: &mut DeviceBuf, shared: &DeviceBuf,
        stream: *mut c_void,
    ) -> Result<()> {
        let rows = routed.bytes() / (HIDDEN * 2);
        if stream.is_null() || !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) {
            return Err("Pinned shared graph addition requires a physical bucket and explicit stream".into());
        }
        let tensor = |span: &DeviceBuf| -> Result<Tensor> {
            let buf = buffer(span, rows * HIDDEN * 2, device)?;
            Ok(Tensor {
                data: buf.data, bytes: buf.bytes, sizes: [rows as i64, HIDDEN as i64, 0],
                strides: [HIDDEN as i64, 1, 0], ndim: 2, dtype: super::pro_megamoe_abi::BF16,
            })
        };
        let routed = tensor(routed)?;
        let shared = tensor(shared)?;
        let status = unsafe { add(device, &routed, &shared, stream) };
        checked(status, self.error, "pinned routed + shared BF16 graph addition")
    }

    fn check(input: &ProBf16Activation, columns: usize) -> Result<()> {
        input.owner.check()?;
        if input.cols != columns
            || !matches!(input.rows, 1 | 8 | 32 | 64 | 128 | 1024 | FULL_PREFILL_ROWS)
            || input.buffer().is_pinned()
            || input.buffer().bytes() != input.rows * columns * 2
        {
            return Err("Pinned SGLang shared operator input geometry differs".into());
        }
        Ok(())
    }

    pub(super) fn clamp(&self, input: &ProBf16Activation) -> Result<ProBf16Activation> {
        Self::check(input, GATE_ROWS)?;
        let bytes = input.rows * INTERMEDIATE * 2;
        input.owner.budget(bytes as u64)?;
        let mut output = DeviceBuf::alloc(bytes)?;
        let status = unsafe {
            (self.clamp)(input.buffer().ptr(), output.ptr_mut(), input.rows as u32, pt_stream())
        };
        drain_shared(status, "SwiGLU clamp")?;
        Ok(ProBf16Activation { data: output, rows: input.rows, cols: INTERMEDIATE, owner: input.owner.child() })
    }

    pub(super) fn allocate_quant(
        owner: &ProOperatorOwner, rows: usize, cols: usize,
    ) -> Result<ProFp8Activation> {
        let (bytes, scale_bytes) = shared_quant_bytes(rows, cols)?;
        owner.budget((bytes + scale_bytes) as u64)?;
        Ok(ProFp8Activation {
            data: DeviceBuf::alloc(bytes)?, scales: DeviceBuf::alloc(scale_bytes)?,
            groups: 1, rows, cols, owner: owner.child(),
        })
    }

    pub(super) fn quantize(&self, input: &ProBf16Activation) -> Result<ProFp8Activation> {
        Self::check(input, input.cols)?;
        let mut output = Self::allocate_quant(&input.owner, input.rows, input.cols)?;
        let status = unsafe {
            (self.quant)(
                input.buffer().ptr(), output.data.ptr_mut(), output.scales.ptr_mut(),
                input.rows as u32, input.cols as u32, pt_stream(),
            )
        };
        drain_shared(status, "FP8 quantization")?;
        Ok(output)
    }
}

#[cfg(test)]
mod full_shared_geometry_tests {
    use super::*;

    #[test]
    fn full_prefill_ue8m0_scales_have_exact_mn_stride() {
        assert_eq!(shared_quant_bytes(8192, 7168).unwrap(), (58_720_256, 458_752));
        assert_eq!(shared_quant_bytes(8192, 3072).unwrap(), (25_165_824, 196_608));
        assert!(shared_quant_bytes(8192, 6144).is_err());
        assert!(shared_quant_bytes(8191, 7168).is_err());
        assert!(shared_quant_bytes(8193, 7168).is_err());
        assert_eq!(shared_quant_bytes(1, 7168).unwrap(), (7168, 224));
    }
}

fn sync_shared(operator: &str) -> Result<()> {
    if let Err(error) = ig_kernels::sync_per_thread() {
        eprintln!("Pinned SGLang shared {operator} could not drain: {error}");
        std::process::exit(1);
    }
    Ok(())
}

fn drain_shared(status: i32, operator: &str) -> Result<()> {
    sync_shared(operator)?;
    shared_cuda_status(status, operator)
}

fn shared_cuda_status(status: i32, operator: &str) -> Result<()> {
    if status != 0 {
        return Err(format!("Pinned SGLang shared {operator} returned CUDA status {status}").into());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProMegaMoeMode {
    W4A8,
    W4A4,
}
impl ProMegaMoeMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::W4A8 => "w4a8",
            Self::W4A4 => "w4a4",
        }
    }

    pub(super) fn abi(self) -> i32 {
        match self {
            Self::W4A8 => W4A8,
            Self::W4A4 => W4A4,
        }
    }
}

fn buffer(storage: &DeviceBuf, bytes: usize, device: i32) -> Result<Buffer> {
    if storage.bytes() != bytes || storage.device() != device || storage.is_pinned() {
        return Err("MegaMoE weights require exact device-resident storage".into());
    }
    Ok(Buffer {
        data: storage.ptr() as *mut c_void,
        bytes: bytes as u64,
    })
}
fn scale(storage: &ProDeviceTensor) -> Result<&DeviceBuf> {
    storage
        .scales
        .as_ref()
        .ok_or_else(|| "MegaMoE scale owner is absent".into())
}
pub struct ProMegaMoeWeightScratch {
    storage: DeviceBuf,
}
impl ProMegaMoeWeightScratch {
    /// Charge this one allocation to the selected rank's startup HBM budget.
    pub const fn bytes() -> usize {
        SCRATCH_BYTES
    }

    pub(super) fn new() -> Result<Self> {
        let storage = DeviceBuf::alloc(Self::bytes())?;
        buffer(&storage, Self::bytes(), ig_kernels::get_device())?;
        Ok(Self { storage })
    }
}

pub(super) struct ProMegaMoeRoutedLayer {
    resident: ProDeviceExpertLayer,
    mode: ProMegaMoeMode,
}
impl ProMegaMoeRoutedLayer {
    /// Consumes the legacy layout. After any failure discard the layer and
    /// reconstruct it from checkpoint bytes if retrying.
    pub(super) fn repack(
        api: &WeightApi,
        resident: ProDeviceExpertLayer,
        mode: ProMegaMoeMode,
        scratch: &mut ProMegaMoeWeightScratch,
    ) -> Result<Self> {
        if resident.gate_rows != INTERMEDIATE
            || resident.gate_cols_packed != HIDDEN / 2
            || resident.down_rows != HIDDEN
            || resident.down_cols_packed != INTERMEDIATE / 2
        {
            return Err("MegaMoE routed geometry differs from the Pro checkpoint".into());
        }
        let device = ig_kernels::get_device();
        let layer = RoutedStorage {
            gate_up: buffer(
                &resident.gate_up.weight,
                LOCAL * GATE_ROWS * HIDDEN / 2,
                device,
            )?,
            gate_up_scale: buffer(scale(&resident.gate_up)?, LOCAL * GATE_SCALE, device)?,
            down: buffer(
                &resident.down.weight,
                LOCAL * HIDDEN * INTERMEDIATE / 2,
                device,
            )?,
            down_scale: buffer(scale(&resident.down)?, LOCAL * DOWN_SCALE, device)?,
        };
        let scratch = buffer(&scratch.storage, ProMegaMoeWeightScratch::bytes(), device)?;
        checked(
            unsafe { (api.repack)(mode.abi(), device, &layer, scratch, pt_stream()) },
            api.error,
            "routed weight transform",
        )?;
        Ok(Self { resident, mode })
    }

    pub(super) fn layer(&self) -> usize {
        self.resident.layer
    }

    pub(super) fn l1_handle(&self) -> Result<ProMegaMoeL1Handle> {
        let resident = &self.resident;
        let device = ig_kernels::get_device();
        Ok(ProMegaMoeL1Handle {
            storage: RoutedStorage {
                gate_up: buffer(&resident.gate_up.weight, LOCAL * GATE_ROWS * HIDDEN / 2, device)?,
                gate_up_scale: buffer(scale(&resident.gate_up)?, LOCAL * GATE_SCALE, device)?,
                down: buffer(&resident.down.weight, LOCAL * HIDDEN * INTERMEDIATE / 2, device)?,
                down_scale: buffer(scale(&resident.down)?, LOCAL * DOWN_SCALE, device)?,
            },
            device,
        })
    }

    /// R3 online expert balance: the four pieces of an expert slot of this layer as (base
    /// address, bytes per slot); slot `s` of a piece starts `s` extents after its base. The
    /// W4A8 and W4A4 layouts both keep an expert's bytes inside its slot.
    pub(super) fn slot_pieces(&self) -> Result<[(*mut c_void, usize); 4]> {
        let storage = self.l1_handle()?.storage;
        Ok([
            (storage.gate_up.data, GATE_ROWS * HIDDEN / 2),
            (storage.gate_up_scale.data, GATE_SCALE),
            (storage.down.data, HIDDEN * INTERMEDIATE / 2),
            (storage.down_scale.data, DOWN_SCALE),
        ])
    }

    /// Expert 0's gate/up weight and scale bytes (R3 hybrid startup self-check).
    /// All resident routed gate/up weight and scale bytes of this layer (layout-switch check).
    pub(super) fn read_gate_up(&self) -> Result<Vec<u8>> {
        let (w, s) = (LOCAL * GATE_ROWS * HIDDEN / 2, LOCAL * GATE_SCALE);
        let mut out = vec![0u8; w + s];
        self.resident.gate_up.weight.read(0, &mut out[..w])?;
        scale(&self.resident.gate_up)?.read(0, &mut out[w..])?;
        Ok(out)
    }

    pub(super) fn read_expert0(&self) -> Result<Vec<u8>> {
        let (w, s) = (GATE_ROWS * HIDDEN / 2, GATE_SCALE);
        let mut out = vec![0u8; w + s];
        self.resident.gate_up.weight.read(0, &mut out[..w])?;
        scale(&self.resident.gate_up)?.read(0, &mut out[w..])?;
        Ok(out)
    }

    /// R3 hybrid prefill: the W4A8-loaded routed tensors read as the W4A4 routed-only operator
    /// while the runtime holds them in the W4A4 gate/up layout (no fused shared experts).
    pub(super) fn views_hybrid_w4a4(&self) -> Result<Weights> {
        if self.mode != ProMegaMoeMode::W4A8 {
            return Err("MegaMoE hybrid prefill views require W4A8-loaded routed weights".into());
        }
        self.views_with([Tensor::empty(); 4])
    }

    /// All tensors are borrowed and only valid while the corresponding Rust
    /// owners remain alive. Keep their owners through CUDA graph destruction.
    pub(super) fn views(&self, shared: Option<&ProMegaMoeSharedA8>) -> Result<Weights> {
        let shared = match (self.mode, shared) {
            (ProMegaMoeMode::W4A8, Some(owner)) => owner.views(),
            (ProMegaMoeMode::W4A4, None) => [Tensor::empty(); 4],
            _ => return Err("MegaMoE shared weights differ from the frozen precision mode".into()),
        };
        self.views_with(shared)
    }

    fn views_with(&self, shared: [Tensor; 4]) -> Result<Weights> {
        let resident = &self.resident;
        let [shared_l1, shared_l1_scale, shared_l2, shared_l2_scale] = shared;
        Ok(Weights {
            l1: matrix(
                &resident.gate_up.weight,
                LOCAL,
                GATE_ROWS,
                HIDDEN / 2,
                I8,
                false,
            ),
            l1_scale: matrix(
                scale(&resident.gate_up)?,
                LOCAL,
                GATE_ROWS,
                GATE_PACK,
                I32,
                true,
            ),
            l2: matrix(
                &resident.down.weight,
                LOCAL,
                HIDDEN,
                INTERMEDIATE / 2,
                I8,
                false,
            ),
            l2_scale: matrix(scale(&resident.down)?, LOCAL, HIDDEN, DOWN_PACK, I32, true),
            shared_l1,
            shared_l1_scale,
            shared_l2,
            shared_l2_scale,
        })
    }
}

/// Match the pinned DeepGEMM dense-loader branch when that branch is selected.
/// Each of W1, W3 and W2 must be processed once before building the shared layout.
pub(super) fn requantize_shared_fp8(
    api: &WeightApi,
    tensor: &mut ProDeviceTensor,
    rows: usize,
    cols: usize,
) -> Result<()> {
    if !matches!(
        (rows, cols),
        (INTERMEDIATE, HIDDEN) | (HIDDEN, INTERMEDIATE)
    ) {
        return Err("Unsupported shared FP8 requantization geometry".into());
    }
    let device = ig_kernels::get_device();
    let weights = buffer(&tensor.weight, rows * cols, device)?;
    let scales = buffer(scale(tensor)?, rows * cols / 128, device)?;

    checked(
        unsafe {
            (api.requant)(
                device,
                rows as i32,
                cols as i32,
                weights,
                scales,
                pt_stream(),
            )
        },
        api.requant_error,
        "shared FP8 requantization",
    )
}

pub(super) struct ProMegaMoeSharedA8 {
    gate_up: DeviceBuf,
    gate_up_scale: DeviceBuf,
    down: DeviceBuf,
    down_scale: DeviceBuf,
    // R3 hybrid prefill: the block-FP8 source scales in the pinned separate shared GEMM layout
    // (merged [W1; W3] and W2, MN-major, four K=128 UE8M0 codes per I32), 0.5 MB per layer.
    hybrid: Option<[DeviceBuf; 2]>,
}

/// R3 hybrid prefill: operands of the separate shared FP8 branch read from a W4A8 layer.
pub(super) struct ProHybridShared<'a> {
    pub(super) gate_up_scale: &'a DeviceBuf,
    pub(super) down: &'a DeviceBuf,
    pub(super) down_scale: &'a DeviceBuf,
}
impl ProMegaMoeSharedA8 {
    /// Layout-only from reference-selected FP8 weights and 128x128 scales.
    /// If the reference dense loader requantizes a shared matrix, prepare
    /// those resulting bytes before passing the inputs here.
    /// `retain`: keep the source scales for the R3 hybrid separate shared branch; `check`:
    /// also verify on this layer that unpacking the packed gate/up restores the source rows.
    pub(super) fn from_block_fp8(
        api: &WeightApi,
        gate: ProDeviceTensor,
        up: ProDeviceTensor,
        down: ProDeviceTensor,
        retain: bool,
        check: bool,
    ) -> Result<Self> {
        let device = ig_kernels::get_device();
        let gate_bytes = INTERMEDIATE * HIDDEN;
        let native_gate_scale = INTERMEDIATE * GATE_PACK;
        let native_down_scale = HIDDEN * DOWN_PACK;
        let input = SharedSource {
            gate: buffer(&gate.weight, gate_bytes, device)?,
            gate_scale: buffer(scale(&gate)?, native_gate_scale, device)?,
            up: buffer(&up.weight, gate_bytes, device)?,
            up_scale: buffer(scale(&up)?, native_gate_scale, device)?,
            down_scale: buffer(scale(&down)?, native_down_scale, device)?,
        };
        buffer(&down.weight, gate_bytes, device)?;
        let hybrid = if retain {
            // Pinned separate shared layout: per packed-K column, the W1 rows then the W3 rows.
            let column = INTERMEDIATE * 4;
            let mut merged = DeviceBuf::alloc(2 * native_gate_scale)?;
            for p in 0..native_gate_scale / column {
                ig_kernels::copy_d2d_async(&mut merged, 2 * p * column, scale(&gate)?, p * column, column)?;
                ig_kernels::copy_d2d_async(&mut merged, (2 * p + 1) * column, scale(&up)?, p * column, column)?;
            }
            let mut down_scale = DeviceBuf::alloc(native_down_scale)?;
            ig_kernels::copy_d2d_async(&mut down_scale, 0, scale(&down)?, 0, native_down_scale)?;
            ig_kernels::sync_per_thread()?;
            Some([merged, down_scale])
        } else {
            None
        };
        let source = if check {
            let mut rows = vec![0u8; 2 * gate_bytes];
            gate.weight.read(0, &mut rows[..gate_bytes])?;
            up.weight.read(0, &mut rows[gate_bytes..])?;
            Some(rows)
        } else {
            None
        };
        let packed = Self {
            gate_up: DeviceBuf::alloc(2 * gate_bytes)?,
            gate_up_scale: DeviceBuf::alloc(GATE_SCALE)?,
            down: down.weight,
            down_scale: DeviceBuf::alloc(DOWN_SCALE)?,
            hybrid,
        };
        let output = SharedDestination {
            gate_up: buffer(&packed.gate_up, 2 * gate_bytes, device)?,
            gate_up_scale: buffer(&packed.gate_up_scale, GATE_SCALE, device)?,
            down_scale: buffer(&packed.down_scale, DOWN_SCALE, device)?,
        };
        checked(
            unsafe { (api.pack_shared)(device, &input, &output, pt_stream()) },
            api.error,
            "shared FP8 weight layout",
        )?;
        if let Some(rows) = source {
            let mut restored = DeviceBuf::alloc(2 * gate_bytes)?;
            unsafe { packed.unpack_gate_up(api, &mut restored, pt_stream())? };
            ig_kernels::sync_per_thread()?;
            let mut back = vec![0u8; 2 * gate_bytes];
            restored.read(0, &mut back)?;
            if back != rows {
                return Err("R3 hybrid: unpacked shared gate/up differs from the source W1/W3 rows".into());
            }
            eprintln!("PRO_R3_HYBRID_CHECK {{\"shared_gate_up_restore\":\"bitwise\",\"bytes\":{}}}", rows.len());
        }
        Ok(packed)
    }

    /// Restore the canonical [W1; W3] rows into `out` (44 MB) on `stream`.
    /// # Safety
    /// Keep `out` resident until the stream drains.
    pub(super) unsafe fn unpack_gate_up(&self, api: &WeightApi, out: &mut DeviceBuf, stream: *mut c_void) -> Result<()> {
        let unpack = api.unpack_shared.ok_or("MegaMoE bridge lacks ds_mm_unpack_shared_gate_up")?;
        let device = ig_kernels::get_device();
        let bytes = 2 * INTERMEDIATE * HIDDEN;
        let (packed, out) = (buffer(&self.gate_up, bytes, device)?, buffer(out, bytes, device)?);
        checked(unsafe { unpack(device, packed, out, stream) }, api.error, "shared gate/up unpack")
    }

    pub(super) fn hybrid(&self) -> Option<ProHybridShared<'_>> {
        self.hybrid.as_ref().map(|[gate_up_scale, down_scale]| ProHybridShared {
            gate_up_scale,
            down: &self.down,
            down_scale,
        })
    }

    fn views(&self) -> [Tensor; 4] {
        [
            matrix(&self.gate_up, 0, GATE_ROWS, HIDDEN, FP8_E4M3, false),
            matrix(&self.gate_up_scale, 0, GATE_ROWS, GATE_PACK, I32, true),
            matrix(&self.down, 0, HIDDEN, INTERMEDIATE, FP8_E4M3, false),
            matrix(&self.down_scale, 0, HIDDEN, DOWN_PACK, I32, true),
        ]
    }
}

fn matrix(
    storage: &DeviceBuf,
    groups: usize,
    rows: usize,
    cols: usize,
    dtype: i32,
    mn_major: bool,
) -> Tensor {
    let (r, c) = (rows as i64, cols as i64);
    let (row_stride, col_stride) = if mn_major { (1, r) } else { (c, 1) };
    let (sizes, strides, ndim) = if groups == 0 {
        ([r, c, 0], [row_stride, col_stride, 0], 2)
    } else {
        ([groups as i64, r, c], [r * c, row_stride, col_stride], 3)
    };
    Tensor {
        data: storage.ptr() as *mut c_void,
        bytes: storage.bytes() as u64,
        sizes,
        strides,
        ndim,
        dtype,
    }
}

#[cfg(test)]
mod r3_hybrid_tests {
    use super::*;

    /// The W4A8 -> W4A4 window maps, checked row by row against DeepGEMM's
    /// `transform_weights_for_mega_moe` for both MMA kinds on the CPU, and byte for byte after
    /// the in-place conversion and back on the GPU.
    #[test]
    fn expected_w4a4_layout_matches_the_deepgemm_window_maps() {
        let (row_bytes, weight_bytes) = (HIDDEN / 2, GATE_ROWS * HIDDEN / 2);
        let mut input = vec![0u8; weight_bytes + GATE_SCALE];
        for row in 0..GATE_ROWS {
            input[row * row_bytes..row * row_bytes + 2].copy_from_slice(&(row as u16).to_le_bytes());
        }
        for word in 0..GATE_ROWS * GATE_PACK {
            let at = weight_bytes + 4 * word;
            input[at..at + 4].copy_from_slice(&(word as u32).to_le_bytes());
        }
        let out = expected_w4a4_expert0(&input).unwrap();
        let row = |r: usize| u16::from_le_bytes([out[r * row_bytes], out[r * row_bytes + 1]]) as usize;
        let window: Vec<usize> = (0..32).map(row).collect();
        assert_eq!(window, [0, 2, 4, 6, 16, 18, 20, 22, 8, 10, 12, 14, 24, 26, 28, 30,
                            1, 3, 5, 7, 17, 19, 21, 23, 9, 11, 13, 15, 25, 27, 29, 31]);
        // Same map in every 32-row window.
        assert!((0..GATE_ROWS).all(|r| row(r) / 32 == r / 32 && row(r) % 32 == window[r % 32]));
        let word = |j: usize| {
            let at = weight_bytes + 4 * j;
            u32::from_le_bytes(out[at..at + 4].try_into().unwrap()) as usize
        };
        let scales: Vec<usize> = (0..32).map(word).collect();
        assert_eq!(scales, [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27,
                            64, 65, 66, 67, 72, 73, 74, 75, 80, 81, 82, 83, 88, 89, 90, 91]);
        // Scale words stay in their 128-word window and their packed-K plane.
        assert!((0..GATE_ROWS * GATE_PACK).all(|j| word(j) / 128 == j / 128));
    }
}
