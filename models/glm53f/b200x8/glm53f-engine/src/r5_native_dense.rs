//! Rank-owned, prepacked SGLang DeepGEMM projections for the GLM-5.3 trunk.
use crate::forward_device::{r5_widen_on_decode_stream, sync_kernel_writes};
use crate::r4_qualified_library::{Identity, Module};
use crate::{Error, Result};
use glm53f_kernels::glm53f::megamoe::interleave_async;
use glm53f_kernels::glm53f::{elementwise, r4_group_rows};
use glm53f_kernels::host::{DeviceBuf, Event, Stream, current_device_index, d2d_async};
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

const MAX_ROWS: usize = 64;
/// GLM-5.3 hidden width: the row width of the MoE input frame.
const HIDDEN: usize = crate::flash_contract::HIDDEN;
const Q_LORA: usize = crate::flash_contract::Q_LORA_RANK;
const KV_LORA: usize = crate::flash_contract::KV_LORA_RANK;
const QKV_PACKED: usize = Q_LORA + KV_LORA;
const END_LAYER: u16 = crate::flash_contract::LAYERS as u16;
const MTP_LAYER: u16 = crate::flash_contract::MTP_LAYER as u16;
const MAX_K: usize = 16384;
const MAX_N: usize = 28672;
const BANK_BUDGET: usize = 20 * 1024 * 1024 * 1024;
type Raw = *mut c_void;
type SetStream = unsafe extern "C" fn(i32, i32, Raw, *mut Raw) -> i32;
type Launch =
    unsafe extern "C" fn(Raw, Raw, SetStream, Raw, *const [Raw; 6], i32, i64, i64, i64) -> i32;
type Activate = unsafe extern "C" fn(Raw, SetStream, Raw, i32, i64, i64, Raw, Raw) -> i32;
type Pack = unsafe extern "C" fn(i32, Raw, i64, i64, Raw, Raw, Raw, Raw) -> i32;
type LastError = unsafe extern "C" fn() -> *const c_char;
/// The combine-overlap entries of the prefill bundle's `libprefill.so`.
type QuantizeRows = unsafe extern "C" fn(Raw, SetStream, i32, Raw, i64, i64, Raw, Raw, Raw) -> i32;
type DenseGemm = unsafe extern "C" fn(Raw, *const [Raw; 5], i32, i64, i64, i64) -> i32;
type DenseGemmOnStream =
    unsafe extern "C" fn(DenseGemm, Raw, SetStream, *const [Raw; 5], i32, i64, i64, i64, Raw) -> i32;
type SetNumSms = unsafe extern "C" fn(Raw, i32, i32) -> i32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Role {
    QkvA,
    QueryB,
    KvB,
    AttentionOut,
    IndexQuery,
    GateUp,
    Down,
}

pub(super) struct Input {
    pub(super) weight: DeviceBuf,
    pub(super) scales: DeviceBuf,
    pub(super) n: usize,
    pub(super) k: usize,
}

struct Weight {
    weight: DeviceBuf,
    scales: DeviceBuf,
    left: usize,
    right: usize,
    k: usize,
    /// A GateUp whose rows (and scales) are interleaved in runs of 8, the layout of DeepGEMM's
    /// Mega MoE kernel: only the BF16 MLP reads it, with the interleaved activation.
    interleaved: bool,
    /// The Mega MoE scales of this weight (one exponent per row and 32 columns, UTCCP order).
    mega_scales: Option<DeviceBuf>,
}

struct Activation {
    _module: Module,
    entry: Raw,
    launch: Activate,
    /// `run_activation_interleaved` of `libactivation_interleaved.so`, for interleaved GateUps.
    interleaved: Option<(Module, Raw)>,
}

/// The startup check of the interleaved shared experts: while they are made the Mega MoE
/// layout, each layer's BF16 MLP runs on the same synthetic rows (1, 8, 32 and 128 rows) before
/// and after its GateUp is interleaved, and the outputs must be byte for byte the same; the
/// first layer that differs stops the startup (Mega MoE verify does not run on it). The rows
/// are deterministic, roughly uniform in [-2, 2).
struct SharedProbe {
    input: DeviceBuf,
    output: DeviceBuf,
    rows: Vec<usize>,
    compared: usize,
    mismatched: usize,
}

impl SharedProbe {
    fn new(max_rows: usize) -> Result<Self> {
        let rows: Vec<usize> = [1, 8, 32, 128].into_iter().filter(|&rows| rows <= max_rows).collect();
        let most = rows.iter().copied().max().unwrap_or(1);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let values: Vec<u8> = (0..most * HIDDEN)
            .flat_map(|_| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^= z >> 31;
                let value = ((z >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let mut input = alloc(values.len())?;
        input.write(0, &values).map_err(error)?;
        Ok(Self { input, output: alloc(most * HIDDEN * 2)?, rows, compared: 0, mismatched: 0 })
    }

    /// The BF16 MLP outputs of `layer` for every row count, read back.
    fn run(&mut self, dense: &Runtime, stream: &Stream, layer: u16) -> Result<Vec<Vec<u8>>> {
        let mut outputs = Vec::with_capacity(self.rows.len());
        for &rows in &self.rows {
            let input = view(&self.input, rows * HIDDEN * 2);
            let mut output = view(&self.output, rows * HIDDEN * 2);
            dense.project_mlp_on(stream, &dense.scratch, layer, rows as u32, &input, &mut output, true, true, None)?;
            sync_kernel_writes(stream, "shared-expert check").map_err(error)?;
            let mut bytes = vec![0u8; rows * HIDDEN * 2];
            output.read(0, &mut bytes).map_err(error)?;
            outputs.push(bytes);
        }
        Ok(outputs)
    }

    /// Compare one layer's outputs; an error names the first differing row count.
    fn compare(&mut self, rank: i32, layer: u16, before: &[Vec<u8>], after: &[Vec<u8>]) -> Result<()> {
        for ((rows, a), b) in self.rows.iter().zip(before).zip(after) {
            self.compared += 1;
            let differing = a.iter().zip(b).filter(|(x, y)| x != y).count();
            if differing > 0 {
                self.mismatched += 1;
                eprintln!("GLM53F_MEGA_SHARED_CHECK rank={rank} layer={layer} rows={rows} mismatched_bytes={differing}");
                return Err(error(format!(
                    "the interleaved shared expert of layer {layer} gives other bytes than the release one on \
                     {rows} probe rows ({differing} bytes); Mega MoE verify is refused"
                )));
            }
        }
        Ok(())
    }
}

impl Activation {
    /// The activation entry that reads the output of `gate_up`'s GEMM.
    fn entry_for(&self, gate_up: &Weight) -> Result<Raw> {
        match (gate_up.interleaved, &self.interleaved) {
            (false, _) => Ok(self.entry),
            (true, Some((_, entry))) => Ok(*entry),
            (true, None) => Err(error("an interleaved GateUp needs the interleaved activation")),
        }
    }
}

/// The shared expert computed beside the MoE combine, from the MoE input frame,
/// with DeepGEMM limited to the SMs the combine leaves.
struct CombineOverlap {
    _module: Module,
    quantize: QuantizeRows,
    gemm: DenseGemmOnStream,
    dense: DenseGemm,
    set_sms: SetNumSms,
    set_sms_entry: Raw,
}

struct Scratch {
    bf16: DeviceBuf,
    fp8: DeviceBuf,
    scale: DeviceBuf,
    output: DeviceBuf,
}

impl Scratch {
    fn open(max_rows: usize) -> Result<Self> {
        Ok(Self {
            bf16: alloc(max_rows * MAX_K * 2)?,
            fp8: alloc(max_rows * MAX_K)?,
            scale: alloc(max_rows * MAX_K / 128)?,
            output: alloc(max_rows * MAX_N * 2)?,
        })
    }
}

struct SharedStream {
    stream: Stream,
    begin: Event,
    done: Event,
    scratch: Scratch,
    early_fork: bool,
    ticket: crate::r7_shared_fork::Ticket,
}

pub(super) struct Runtime {
    _modules: [Module; 3],
    stream: Arc<Mutex<Stream>>,
    pointer: usize,
    owner: ThreadId,
    rank: i32,
    bank: BTreeMap<(u16, Role), Weight>,
    bf16_bank: BTreeMap<(u16, Role), DeviceBuf>,
    bank_bytes: usize,
    max_rows: usize,
    scratch: Scratch,
    shared: Option<SharedStream>,
    /// Rows the shared stream's private scratch holds.
    shared_rows: usize,
    launch: Launch,
    activation: Option<Activation>,
    overlap: Option<CombineOverlap>,
    pack: Pack,
    pack_error: LastError,
    quant: Raw,
    gemm: Raw,
    set_stream: SetStream,
}

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("r5-native-dense: {message}"))
}

fn raw(buffer: &DeviceBuf) -> Raw {
    buffer.ptr().cast_mut().cast()
}

fn alloc(bytes: usize) -> Result<DeviceBuf> {
    DeviceBuf::alloc(bytes).map_err(error)
}

fn view(buffer: &DeviceBuf, bytes: usize) -> DeviceBuf {
    assert!(bytes <= buffer.bytes());
    DeviceBuf::from_dev_ptr(buffer.ptr().cast_mut(), bytes)
}

fn module(directory: &Path, manifest: &serde_json::Value, file: &'static str) -> Result<Module> {
    let item = &manifest["modules"][file];
    let field = |key| {
        item[key]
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
    pub(super) fn open(directory: &Path, stream: Arc<Mutex<Stream>>) -> Result<Self> {
        Self::open_capacity(directory, stream, MAX_ROWS)
    }
    pub(super) fn open_capacity(
        directory: &Path,
        stream: Arc<Mutex<Stream>>,
        max_rows: usize,
    ) -> Result<Self> {
        if !(1..=crate::serving_batch::MAX_STEP_ROWS).contains(&max_rows) {
            return Err(error("invalid explicit projection row budget"));
        }

        let rank = current_device_index();
        if !(0..8).contains(&rank) {
            return Err(error("rank is outside DP8"));
        }
        let pointer = stream.lock().map_err(error)?.as_raw() as usize;
        if pointer == 0 {
            return Err(error("explicit rank stream is required"));
        }
        let data = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let manifest = serde_json::from_slice(&data).map_err(error)?;
        let dense = module(directory, &manifest, "libdense.so")?;
        if max_rows > 64 {
            let capacity = unsafe {
                std::mem::transmute::<Raw, unsafe extern "C" fn() -> i32>(
                    dense.symbol(b"r5_deepgemm_capacity_rows\0")?,
                )
            };
            if unsafe { capacity() } < max_rows as i32 {
                return Err(error(
                    "native module capacity is smaller than the explicit row budget",
                ));
            }
        }

        let flat = module(directory, &manifest, "libflat.so")?;
        let packing = module(directory, &manifest, "libpack.so")?;
        let launch = unsafe {
            std::mem::transmute::<Raw, Launch>(
                dense.symbol(b"r5_deepgemm_quant_dense_on_stream\0")?,
            )
        };
        let pack = unsafe {
            std::mem::transmute::<Raw, Pack>(packing.symbol(b"r5_moe_pack_projection_weights\0")?)
        };
        let pack_error = unsafe {
            std::mem::transmute::<Raw, LastError>(
                packing.symbol(b"r5_moe_weight_pack_last_error\0")?,
            )
        };
        let quant = flat.symbol(b"__tvm_ffi_per_token_group_quant\0")?;
        let gemm = Module::process_symbol(b"__tvm_ffi_fp8_fp4_gemm_nt\0")?;
        let set_stream = unsafe {
            std::mem::transmute::<Raw, SetStream>(Module::process_symbol(b"TVMFFIEnvSetStream\0")?)
        };
        Ok(Self {
            _modules: [dense, flat, packing],
            stream,
            pointer,
            owner: thread::current().id(),
            rank,
            bank: BTreeMap::new(),
            bf16_bank: BTreeMap::new(),
            bank_bytes: 0,
            max_rows,
            scratch: Scratch::open(max_rows)?,
            shared: None,
            shared_rows: 0,
            launch,
            activation: None,
            overlap: None,
            pack,
            pack_error,
            quant,
            gemm,
            set_stream,
        })
    }

    pub(super) fn configure_bf16_mlp(&mut self, directory: &Path) -> Result<()> {
        let manifest = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let manifest = serde_json::from_slice(&manifest).map_err(error)?;
        let activation = module(directory, &manifest, "libactivation.so")?;
        let entry = activation.symbol(b"__tvm_ffi_run_activation\0")?;
        let launch = unsafe {
            std::mem::transmute::<Raw, Activate>(
                self._modules[0].symbol(b"r5_deepgemm_bf16_silu\0")?,
            )
        };
        self.activation = Some(Activation {
            _module: activation,
            entry,
            launch,
            interleaved: None,
        });
        Ok(())
    }

    /// Make the shared experts of `layers` the Mega MoE layout, after packing, with the BF16
    /// MLP configured and DeepGEMM initialized (the startup check below runs the BF16 MLP;
    /// the MoE runtime initializes DeepGEMM): each GateUp's rows and release scales are interleaved in runs of 8 in
    /// place, GateUp and Down keep their Mega MoE scales, and the BF16 MLP of those layers
    /// switches to `run_activation_interleaved` of `directory`'s `libactivation_interleaved.so`
    /// (the bundle that holds the activation library). Returns the bytes the scales add.
    pub(super) fn prepare_mega_shared(
        &mut self,
        stream: &Stream,
        directory: &Path,
        layers: std::ops::Range<u16>,
    ) -> Result<usize> {
        self.check_stream(stream)?;
        let activation = self
            .activation
            .as_mut()
            .ok_or_else(|| error("Mega MoE shared experts need the BF16 MLP"))?;
        if activation.interleaved.is_some() {
            return Err(error("the shared experts are made the Mega MoE layout once"));
        }
        let manifest = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let manifest = serde_json::from_slice(&manifest).map_err(error)?;
        let library = module(directory, &manifest, "libactivation_interleaved.so")?;
        let entry = library.symbol(b"__tvm_ffi_run_activation_interleaved\0")?;
        activation.interleaved = Some((library, entry));
        let (n, k, width) = (4096, HIDDEN, 2048);
        let stage = (alloc(n * k)?, alloc(n * (k / 128))?);
        let mut probe = SharedProbe::new(self.max_rows)?;
        let mut added = 0;
        let all_mxfp8 = layers.clone().all(|layer| {
            self.bank
                .get(&(layer, Role::GateUp))
                .is_some_and(|w| w.interleaved && w.mega_scales.is_some())
                && self
                    .bank
                    .get(&(layer, Role::Down))
                    .is_some_and(|w| w.mega_scales.is_some())
        });
        if all_mxfp8 {
            eprintln!(
                "GLM53F_MEGA_MOE_VERIFY rank={} interleaved_shared_layers={} mxfp8_1x32=1",
                self.rank,
                layers.len()
            );
            return Ok(0);
        }
        for layer in layers.clone() {
            let before = probe.run(self, stream, layer)?;
            let down = self
                .bank
                .get_mut(&(layer, Role::Down))
                .ok_or_else(|| error(format!("missing layer {layer} Down")))?;
            if (down.left, down.right, down.k) != (k, 0, width) || down.mega_scales.is_some() {
                return Err(error(format!("layer {layer} Down is not a shared expert's")));
            }
            let scales = crate::r5_native_moe::upload_mega_scales(&down.scales, 1, k, width, false)?;
            added += scales.bytes();
            down.mega_scales = Some(scales);
            let up = self
                .bank
                .get_mut(&(layer, Role::GateUp))
                .ok_or_else(|| error(format!("missing layer {layer} GateUp")))?;
            if (up.left, up.right, up.k) != (width, width, k) || up.interleaved || up.mega_scales.is_some() {
                return Err(error(format!("layer {layer} GateUp is not a shared expert's")));
            }
            let scales = crate::r5_native_moe::upload_mega_scales(&up.scales, 1, n, k, true)?;
            added += scales.bytes();
            up.mega_scales = Some(scales);
            // Safety: both stages hold a whole GateUp and its scales; they and the weight stay
            // alive until the drain below, and the stream orders each copy before its
            // interleave.
            let copied = unsafe { d2d_async(stream, raw(&stage.0), raw(&up.weight), n * k) }
                .and_then(|()| interleave_async(stream, &up.weight, &stage.0, 1, n, k))
                .and_then(|()| unsafe { d2d_async(stream, raw(&stage.1), raw(&up.scales), n * (k / 128)) })
                .and_then(|()| interleave_async(stream, &up.scales, &stage.1, k / 512, n, 4));
            drain_or_abort(stream);
            copied.map_err(error)?;
            up.interleaved = true;
            let after = probe.run(self, stream, layer)?;
            probe.compare(self.rank, layer, &before, &after)?;
        }
        eprintln!(
            "GLM53F_MEGA_MOE_VERIFY rank={} interleaved_shared_layers={} shared_scale_bytes={added}",
            self.rank,
            layers.len()
        );
        let rows: Vec<String> = probe.rows.iter().map(|r| r.to_string()).collect();
        eprintln!(
            "GLM53F_MEGA_SHARED_CHECK_SUMMARY rank={} layers={} rows={} compared={} mismatched={}",
            self.rank,
            layers.len(),
            rows.join(","),
            probe.compared,
            probe.mismatched
        );
        Ok(added)
    }

    /// Load the quantize-only and GEMM-only entries and DeepGEMM's SM limit.
    pub(super) fn configure_combine_overlap(&mut self, directory: &Path) -> Result<()> {
        if self.activation.is_none() || self.overlap.is_some() {
            return Err(error("the combine overlap requires one prepared BF16 activation owner"));
        }
        let manifest = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let manifest = serde_json::from_slice(&manifest).map_err(error)?;
        let layer = module(directory, &manifest, "libprefill.so")?;
        let overlap = unsafe {
            CombineOverlap {
                quantize: std::mem::transmute::<Raw, QuantizeRows>(
                    layer.symbol(b"r10_quantize_rows_on_stream\0")?,
                ),
                gemm: std::mem::transmute::<Raw, DenseGemmOnStream>(
                    layer.symbol(b"r10_dense_gemm_on_stream\0")?,
                ),
                set_sms: std::mem::transmute::<Raw, SetNumSms>(
                    layer.symbol(b"r10_deepgemm_set_num_sms\0")?,
                ),
                dense: std::mem::transmute::<Raw, DenseGemm>(
                    self._modules[0].symbol(b"r5_deepgemm_dense\0")?,
                ),
                set_sms_entry: Module::process_symbol(b"__tvm_ffi_set_num_sms\0")?,
                _module: layer,
            }
        };
        self.overlap = Some(overlap);
        Ok(())
    }

    /// DeepGEMM launches with programmatic dependent launch from now on (process
    /// wide; every DeepGEMM kernel this process launches waits before reading its inputs).
    pub(super) fn enable_deepgemm_pdl(&self, directory: &Path) -> Result<()> {
        type SetPdl = unsafe extern "C" fn(Raw, i32) -> i32;
        let manifest = std::fs::read(directory.join("manifest.json")).map_err(error)?;
        let manifest = serde_json::from_slice(&manifest).map_err(error)?;
        let layer = module(directory, &manifest, "libprefill.so")?;
        let set = unsafe { std::mem::transmute::<Raw, SetPdl>(layer.symbol(b"r10_deepgemm_set_pdl\0")?) };
        let entry = Module::process_symbol(b"__tvm_ffi_set_pdl\0")?;
        let status = unsafe { set(entry, 1) };
        // The prefill MoE owner keeps the same library loaded for the process lifetime.
        std::mem::forget(layer);
        if status != 0 {
            return Err(error(format!("DeepGEMM PDL switch returned {status}")));
        }
        Ok(())
    }

    pub(super) fn overlaps_combine(&self) -> bool {
        self.overlap.is_some()
    }

    /// Quantize the BF16 MLP input rows into the MoE frame (FP8 rows, UE8M0 scales
    /// MN-major with rows padded to 4) with this owner's gate/up quantizer.
    pub(super) fn quantize_into_frame(
        &self,
        stream: &Stream,
        rows: u32,
        input: &DeviceBuf,
        frame: (&DeviceBuf, &DeviceBuf),
    ) -> Result<()> {
        self.check_stream(stream)?;
        let overlap = self
            .overlap
            .as_ref()
            .ok_or_else(|| error("the combine overlap was not configured"))?;
        let m = rows as usize;
        let (fp8, scales) = frame;
        if !(1..=self.max_rows).contains(&m)
            || input.bytes() != m * HIDDEN * 2
            || fp8.bytes() < m * HIDDEN
            || scales.bytes() < (HIDDEN / 512) * m.div_ceil(4) * 4 * 4
        {
            return Err(error("invalid MoE frame quantization geometry"));
        }
        let status = unsafe {
            (overlap.quantize)(
                self.quant,
                self.set_stream,
                self.rank,
                stream.as_raw(),
                m as i64,
                HIDDEN as i64,
                raw(input),
                raw(fp8),
                raw(scales),
            )
        };
        if status != 0 {
            return Err(error(format!("MoE frame quantization returned {status}")));
        }
        Ok(())
    }

    /// The shared MLP from rows `quantize_into_frame` wrote, the down projection
    /// in BF16 into `output`, with DeepGEMM leaving `spare_sms` of the device's SMs to the
    /// communication kernels (every SM again afterwards).
    pub(super) fn project_bf16_mlp_from_frame(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        frame: (&DeviceBuf, &DeviceBuf),
        output: &mut DeviceBuf,
        spare_sms: i32,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let overlap = self
            .overlap
            .as_ref()
            .ok_or_else(|| error("the combine overlap was not configured"))?;
        let limit = |sms| -> Result<()> {
            match unsafe { (overlap.set_sms)(overlap.set_sms_entry, self.rank, sms) } {
                0 => Ok(()),
                status => Err(error(format!("DeepGEMM SM limit {sms} returned {status}"))),
            }
        };
        if spare_sms <= 0 {
            return Err(error("the combine overlap must leave SMs to the combine"));
        }
        limit(-spare_sms)?;
        let result = self.project_from_frame(stream, overlap, layer, rows, frame, output);
        // 0 restores every SM of the device for the following DeepGEMM launches.
        let restored = limit(0);
        result.and(restored)
    }

    fn project_from_frame(
        &self,
        stream: &Stream,
        overlap: &CombineOverlap,
        layer: u16,
        rows: u32,
        frame: (&DeviceBuf, &DeviceBuf),
        output: &mut DeviceBuf,
    ) -> Result<()> {
        let activation = self
            .activation
            .as_ref()
            .ok_or_else(|| error("BF16 activation is not prepared"))?;
        let up = self
            .bank
            .get(&(layer, Role::GateUp))
            .ok_or_else(|| error("missing fused GateUp"))?;
        let down = self
            .bank
            .get(&(layer, Role::Down))
            .ok_or_else(|| error("missing Down"))?;
        let _ = activation.entry_for(up)?;
        let m = rows as usize;
        let width = up.left;
        let (fp8, scales) = frame;
        if !(1..=self.max_rows).contains(&m)
            || up.k != HIDDEN
            || width != up.right
            || width != down.k
            || down.left != up.k
            || down.right != 0
            || fp8.bytes() < m * HIDDEN
            || scales.bytes() < (HIDDEN / 512) * m.div_ceil(4) * 4 * 4
            || output.bytes() != m * down.left * 2
        {
            return Err(error("invalid BF16 MLP geometry from the MoE frame"));
        }
        let n = up.left + up.right;
        let operands = [raw(fp8), raw(scales), raw(&up.weight), raw(&up.scales), raw(&self.scratch.output)];
        let status = unsafe {
            (overlap.gemm)(
                overlap.dense,
                self.gemm,
                self.set_stream,
                &operands,
                self.rank,
                m as i64,
                n as i64,
                up.k as i64,
                stream.as_raw(),
            )
        };
        if status != 0 {
            return Err(error(format!("FP8 gate/up {m}x{n}x{} from the frame returned {status}", up.k)));
        }
        let mut activated = view(&self.scratch.bf16, m * width * 2);
        if up.interleaved {
            glm53f_kernels::glm53f::flash_ops::swiglu_clamped_interleaved_bf16(
                stream,
                &self.scratch.output,
                &mut activated,
                m,
                width,
                crate::flash_contract::SWIGLU_LIMIT,
            )
            .map_err(error)?;
        } else {
            // GLM-5.3-Flash requires clamped SwiGLU (limit = 10.0) on dense and shared MLPs.
            glm53f_kernels::glm53f::flash_ops::swiglu_clamped_bf16(
                stream,
                &self.scratch.output,
                &mut activated,
                m,
                width,
                crate::flash_contract::SWIGLU_LIMIT,
            )
            .map_err(error)?;
        }
        self.launch_bf16_to(stream, &self.scratch, down, m, &activated, output)
    }

    pub(super) fn configure_shared_overlap(&mut self) -> Result<()> {
        if self.activation.is_none() || self.shared.is_some() {
            return Err(error(
                "shared overlap requires one prepared BF16 activation owner",
            ));
        }
        self.shared = Some(SharedStream {
            stream: Stream::new_nonblocking().map_err(error)?,
            begin: Event::new_disable_timing().map_err(error)?,
            done: Event::new_disable_timing().map_err(error)?,
            scratch: Scratch::open(self.max_rows)?,
            early_fork: crate::r7_bf16_chain::requested(crate::r7_shared_fork::SWITCH)?,
            ticket: crate::r7_shared_fork::Ticket::default(),
        });
        self.shared_rows = self.max_rows;
        Ok(())
    }

    /// The shared stream for the shared MLP of verify passes, with a private
    /// scratch of `rows` rows (the largest verify pass) and no early shared-MLP fork.
    pub(super) fn configure_verify_shared_overlap(&mut self, rows: usize) -> Result<()> {
        if self.activation.is_none() || self.shared.is_some() || !(1..=self.max_rows).contains(&rows) {
            return Err(error(
                "verify shared overlap requires one prepared BF16 activation owner and a row budget",
            ));
        }
        self.shared = Some(SharedStream {
            stream: Stream::new_nonblocking().map_err(error)?,
            begin: Event::new_disable_timing().map_err(error)?,
            done: Event::new_disable_timing().map_err(error)?,
            scratch: Scratch::open(rows)?,
            early_fork: false,
            ticket: crate::r7_shared_fork::Ticket::default(),
        });
        self.shared_rows = rows;
        Ok(())
    }

    /// Rows a verify shared-MLP fork admits (0 without the shared stream).
    pub(super) fn verify_shared_rows(&self) -> usize {
        match &self.shared {
            Some(shared) if !shared.early_fork => self.shared_rows,
            _ => 0,
        }
    }

    /// Fork the shared MLP of a routed layer (the MTP layer included) onto the
    /// shared stream once `origin` has produced `input`: BF16 rows in, BF16 rows out, the
    /// same quantization, GEMMs and activation as `project_bf16_mlp_to_bf16`, from the shared
    /// stream's private scratch. `join_shared` makes `origin` wait for `output`.
    pub(super) fn fork_verify_shared_mlp(
        &self,
        origin: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        self.check_stream(origin)?;
        let shared = self
            .shared
            .as_ref()
            .filter(|shared| !shared.early_fork)
            .ok_or_else(|| error("the verify shared stream is not prepared"))?;
        if !(3..=MTP_LAYER).contains(&layer) || rows == 0 || rows as usize > self.shared_rows {
            return Err(error("a verify shared fork needs a routed layer within the row budget"));
        }
        shared.begin.record(origin).map_err(error)?;
        shared.stream.wait(&shared.begin).map_err(error)?;
        let launch = self.project_mlp_on(
            &shared.stream,
            &shared.scratch,
            layer,
            rows,
            input,
            output,
            true,
            true,
            None,
        );
        let recorded = shared.done.record(&shared.stream).map_err(error);
        if launch.is_err() && recorded.is_ok() {
            // A partially submitted branch still belongs to the origin capture.
            let _ = origin.wait(&shared.done);
        }
        launch.and(recorded)
    }

    pub(super) fn prepare_shared_before_router(&self, origin: &Stream) -> Result<()> {
        self.check_stream(origin)?;
        let shared = self
            .shared
            .as_ref()
            .filter(|shared| shared.early_fork)
            .ok_or_else(|| error("early shared-MLP dependency was not cold-prepared"))?;
        shared.ticket.prepare()?;
        let result = shared
            .begin
            .record(origin)
            .and_then(|_| shared.stream.wait(&shared.begin))
            .map_err(error);
        if result.is_err() {
            shared.ticket.cancel();
        }
        result
    }

    pub(super) fn cancel_shared_before_router(&self, origin: &Stream) -> Result<()> {
        self.check_stream(origin)?;
        let shared = self
            .shared
            .as_ref()
            .filter(|shared| shared.early_fork)
            .ok_or_else(|| error("early shared-MLP dependency was not cold-prepared"))?;
        if shared.ticket.cancel() {
            // Join this epoch's wait-only branch, never a previous epoch's done event.
            shared.done.record(&shared.stream).map_err(error)?;
            origin.wait(&shared.done).map_err(error)?;
        }
        Ok(())
    }

    pub(super) fn overlaps_shared(&self) -> bool {
        self.shared.is_some()
    }

    pub(super) fn launch_shared(
        &self,
        origin: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        input_bf16: bool,
    ) -> Result<()> {
        self.launch_shared_with_output(origin, layer, rows, input, output, input_bf16, false)
    }

    pub(super) fn launch_shared_bf16(
        &self,
        origin: &Stream,
        layer: u16,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        self.launch_shared_with_output(origin, layer, 1, input, output, true, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_shared_with_output(
        &self,
        origin: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        input_bf16: bool,
        output_bf16: bool,
    ) -> Result<()> {
        self.check_stream(origin)?;
        let shared = self
            .shared
            .as_ref()
            .ok_or_else(|| error("shared stream is not prepared"))?;
        if !(3..END_LAYER).contains(&layer) || (output_bf16 && rows != 1) {
            return Err(error("shared stream requires a routed trunk layer"));
        }
        if shared.early_fork && output_bf16 {
            shared.ticket.consume()?;
        } else {
            shared.begin.record(origin).map_err(error)?;
            shared.stream.wait(&shared.begin).map_err(error)?;
        }
        let launch = self.project_mlp_on(
            &shared.stream,
            &shared.scratch,
            layer,
            rows,
            input,
            output,
            input_bf16,
            output_bf16,
            None,
        );
        let recorded = shared.done.record(&shared.stream).map_err(error);
        if launch.is_err() && recorded.is_ok() {
            // A partially submitted branch still belongs to the origin capture.
            let _ = origin.wait(&shared.done);
        }
        launch.and(recorded)
    }

    pub(super) fn join_shared(&self, origin: &Stream) -> Result<()> {
        self.check_stream(origin)?;
        let shared = self
            .shared
            .as_ref()
            .ok_or_else(|| error("shared stream is not prepared"))?;
        origin.wait(&shared.done).map_err(error)
    }

    /// Layer `layer`'s shared expert in the Mega MoE layout ([`Self::prepare_mega_shared`]):
    /// the interleaved GateUp, its Mega MoE scales, Down and its Mega MoE scales.
    pub(super) fn mega_shared(&self, layer: u16) -> Result<[Raw; 4]> {
        let up = self.bank.get(&(layer, Role::GateUp));
        let down = self.bank.get(&(layer, Role::Down));
        match (up, down) {
            (Some(up), Some(down)) if up.interleaved => match (&up.mega_scales, &down.mega_scales) {
                (Some(up_scales), Some(down_scales)) => {
                    Ok([raw(&up.weight), raw(up_scales), raw(&down.weight), raw(down_scales)])
                }
                _ => Err(error(format!("layer {layer} shared expert has no Mega MoE scales"))),
            },
            _ => Err(error(format!("layer {layer} shared expert is not in the Mega MoE layout"))),
        }
    }

    pub(super) fn has_bf16_mlp(&self) -> bool {
        self.activation.is_some()
    }

    pub(super) fn contains(&self, layer: u16, role: Role) -> bool {
        self.bank.contains_key(&(layer, role)) || self.bf16_bank.contains_key(&(layer, role))
    }

    /// Resident BF16 dequantized weight for `(layer, role)`, if packed via [`Self::pack_bf16`].
    pub(super) fn bf16_weight(&self, layer: u16, role: Role) -> Option<&DeviceBuf> {
        self.bf16_bank.get(&(layer, role))
    }

    /// Borrow the dense runtime's existing BF16 scratch (`scratch.output` for gate_up [rows, 2*inter]
    /// and `scratch.bf16` for clamped SwiGLU [rows, inter]) so BF16 dense MLPs allocate zero extra scratch.
    pub(super) fn bf16_mlp_scratch(&self, rows: usize, inter: usize) -> Result<(DeviceBuf, DeviceBuf)> {
        if !(1..=self.max_rows).contains(&rows) || 2 * inter > MAX_N || inter > MAX_K {
            return Err(error("invalid BF16 dense MLP scratch geometry"));
        }
        Ok((
            view(&self.scratch.output, rows * 2 * inter * 2),
            view(&self.scratch.bf16, rows * inter * 2),
        ))
    }

    /// Dequantize block-FP8 checkpoint weights directly to BF16 (`dequant_block_bf16`), matching
    /// vLLM's BF16 MLA projections (`_FP8_ATTN_PROJS`) and eliminating double-quantization loss on
    /// early dense MLPs (`layers 0..3`).
    pub(super) fn pack_bf16(
        &mut self,
        stream: &Stream,
        layer: u16,
        role: Role,
        sources: &[Input],
    ) -> Result<()> {
        self.check_stream(stream)?;
        let split = matches!(role, Role::QkvA | Role::GateUp);
        if sources.len() != if split { 2 } else { 1 }
            || self.bank.contains_key(&(layer, role))
            || self.bf16_bank.contains_key(&(layer, role))
        {
            return Err(error("invalid or duplicate BF16 projection role"));
        }
        let left = sources[0].n;
        let right = sources.get(1).map_or(0, |input| input.n);
        let k = sources[0].k;
        let n = left + right;
        if !(512..=MAX_K).contains(&k)
            || k % 128 != 0
            || !(64..=MAX_N).contains(&n)
            || sources.iter().any(|input| {
                input.k != k
                    || input.n == 0
                    || input.weight.bytes() != input.n * k
                    || input.scales.bytes() != input.n.div_ceil(128) * (k / 128) * 4
            })
        {
            return Err(error(format!(
                "invalid BF16 checkpoint geometry for layer {layer} {role:?}"
            )));
        }
        let weight = alloc(n * k * 2)?;
        let total = self
            .bank_bytes
            .checked_add(weight.bytes())
            .ok_or_else(|| error("weight budget overflow"))?;
        if total > BANK_BUDGET {
            return Err(error("resident packed projection budget exceeded"));
        }
        let mut row_offset = 0usize;
        for src in sources {
            let mut dst_slice =
                DeviceBuf::from_dev_ptr(weight.ptr_at(row_offset * k * 2).cast_mut(), src.n * k * 2);
            let scale_dims = (src.n.div_ceil(128) as u32, (k / 128) as u32);
            glm53f_kernels::glm53f::dequant::dequant_block_bf16(
                stream,
                &src.weight,
                &src.scales,
                &mut dst_slice,
                src.n as u32,
                k as u32,
                scale_dims,
            )
            .map_err(error)?;
            row_offset += src.n;
        }
        drain_or_abort(stream);
        self.bf16_bank.insert((layer, role), weight);
        self.bank_bytes = total;
        Ok(())
    }

    /// Pack a shared expert projection directly from checkpoint block-FP8 weights into SM100
    /// Mega MoE 1x32 MXFP8 layout (interleaved GateUp + UTCCP 1x32 UE8M0 scales).
    pub(super) fn pack_mega_shared_1x32(
        &mut self,
        stream: &Stream,
        layer: u16,
        role: Role,
        sources: &[Input],
    ) -> Result<()> {
        self.check_stream(stream)?;
        let split = role == Role::GateUp;
        if !matches!(role, Role::GateUp | Role::Down)
            || sources.len() != if split { 2 } else { 1 }
            || self.bank.contains_key(&(layer, role))
            || self.bf16_bank.contains_key(&(layer, role))
        {
            return Err(error("invalid or duplicate Mega shared 1x32 role"));
        }
        let left = sources[0].n;
        let right = sources.get(1).map_or(0, |input| input.n);
        let k = sources[0].k;
        let n = left + right;
        if n % 128 != 0
            || k % 128 != 0
            || (split && left % 128 != 0)
            || sources.iter().any(|input| {
                input.k != k
                    || input.n == 0
                    || input.weight.bytes() != input.n * k
                    || input.scales.bytes() != input.n.div_ceil(128) * (k / 128) * 4
            })
        {
            return Err(error(format!(
                "invalid Mega shared 1x32 geometry for layer {layer} {role:?}"
            )));
        }
        let weight = alloc(n * k)?;
        let mega_scales = alloc((k / 128) * n * 4)?;
        let total = self
            .bank_bytes
            .checked_add(weight.bytes() + mega_scales.bytes())
            .ok_or_else(|| error("weight budget overflow"))?;
        if total > BANK_BUDGET {
            return Err(error("resident packed projection budget exceeded"));
        }
        let merged = if split {
            let data = alloc(n * k)?;
            let scale = alloc((n / 128) * (k / 128) * 4)?;
            let first = &sources[0];
            let second = &sources[1];
            let copies = [
                (raw(&data), &first.weight),
                (data.ptr_at(first.weight.bytes()).cast_mut().cast(), &second.weight),
                (raw(&scale), &first.scales),
                (scale.ptr_at(first.scales.bytes()).cast_mut().cast(), &second.scales),
            ];
            for (to, from) in copies {
                if let Err(failure) = unsafe { d2d_async(stream, to, raw(from), from.bytes()) } {
                    drain_or_abort(stream);
                    return Err(error(failure));
                }
            }
            Some((data, scale))
        } else {
            None
        };
        let (src_w, src_s) = merged
            .as_ref()
            .map_or((&sources[0].weight, &sources[0].scales), |(d, s)| (d, s));
        let pack_res = glm53f_kernels::glm53f::megamoe::pack_mxfp8_1x32_async(
            stream,
            src_w,
            src_s,
            &weight,
            &mega_scales,
            n,
            k,
            split,
        );
        drain_or_abort(stream);
        pack_res.map_err(error)?;
        self.bank.insert(
            (layer, role),
            Weight {
                weight,
                scales: DeviceBuf::from_dev_ptr(std::ptr::null_mut(), 0),
                left,
                right,
                k,
                interleaved: split,
                mega_scales: Some(mega_scales),
            },
        );
        self.bank_bytes = total;
        Ok(())
    }

    pub(super) fn bytes(&self) -> usize {
        self.bank_bytes
    }

    fn check_stream(&self, stream: &Stream) -> Result<()> {
        if self.owner != thread::current().id()
            || current_device_index() != self.rank
            || stream.as_raw() as usize != self.pointer
        {
            return Err(error("foreign rank actor or projection stream"));
        }
        Ok(())
    }

    pub(super) fn pack(
        &mut self,
        stream: &Stream,
        layer: u16,
        role: Role,
        sources: &[Input],
    ) -> Result<()> {
        self.check_stream(stream)?;
        let split = matches!(role, Role::QkvA | Role::GateUp);
        if sources.len() != if split { 2 } else { 1 } || self.bank.contains_key(&(layer, role)) {
            return Err(error("invalid or duplicate projection role"));
        }
        let left = sources[0].n;
        let right = sources.get(1).map_or(0, |input| input.n);
        let k = sources[0].k;
        let n = left + right;
        if !(512..=MAX_K).contains(&k)
            || k % 512 != 0
            || !(64..=MAX_N).contains(&n)
            || (split && left % 128 != 0)
            || sources.iter().any(|input| {
                input.k != k
                    || input.n == 0
                    || input.n % 64 != 0
                    || input.weight.bytes() != input.n * k
                    || input.scales.bytes() != input.n.div_ceil(128) * (k / 128) * 4
            })
        {
            return Err(error(format!(
                "invalid checkpoint geometry for layer {layer} {role:?}"
            )));
        }
        let weight = alloc(n * k)?;
        let scales = alloc(n * (k / 128))?;
        let total = self
            .bank_bytes
            .checked_add(weight.bytes() + scales.bytes())
            .ok_or_else(|| error("weight budget overflow"))?;
        if total > BANK_BUDGET {
            return Err(error("resident packed projection budget exceeded"));
        }
        let merged = if split {
            let data = alloc(n * k)?;
            let scale = alloc(n.div_ceil(128) * (k / 128) * 4)?;
            // The first half ends on a checkpoint scale block boundary. Both
            // temporary owners remain live until the pack stream is drained.
            let first = &sources[0];
            let second = &sources[1];
            let copies = [
                (raw(&data), &first.weight),
                (
                    data.ptr_at(first.weight.bytes()).cast_mut().cast(),
                    &second.weight,
                ),
                (raw(&scale), &first.scales),
                (
                    scale.ptr_at(first.scales.bytes()).cast_mut().cast(),
                    &second.scales,
                ),
            ];
            for (to, from) in copies {
                if let Err(failure) = unsafe { d2d_async(stream, to, raw(from), from.bytes()) } {
                    drain_or_abort(stream);
                    return Err(error(failure));
                }
            }
            Some((data, scale))
        } else {
            None
        };
        let (source, source_scales) = merged
            .as_ref()
            .map_or((&sources[0].weight, &sources[0].scales), |(data, scale)| {
                (data, scale)
            });
        let code = unsafe {
            (self.pack)(
                self.rank,
                stream.as_raw(),
                n as i64,
                k as i64,
                raw(source),
                raw(source_scales),
                raw(&weight),
                raw(&scales),
            )
        };
        drain_or_abort(stream);
        if code != 0 {
            let message = unsafe { (self.pack_error)() };
            let text = if message.is_null() {
                "unknown pack failure".into()
            } else {
                unsafe { CStr::from_ptr(message) }.to_string_lossy()
            };
            return Err(error(format!("layer {layer} {role:?} pack failed: {text}")));
        }
        self.bank.insert(
            (layer, role),
            Weight {
                weight,
                scales,
                left,
                right,
                k,
                interleaved: false,
                mega_scales: None,
            },
        );
        self.bank_bytes = total;
        Ok(())
    }

    /// Project QKV and return its BF16 storage for the immediately following norms.
    pub(super) fn project_qkv(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        qa: &mut DeviceBuf,
        kva: &mut DeviceBuf,
    ) -> Result<DeviceBuf> {
        self.project(stream, layer, Role::QkvA, rows, input, (qa, Some(kva)))?;
        Ok(view(&self.scratch.output, rows as usize * QKV_PACKED * 2))
    }

    pub(super) fn project(
        &self,
        stream: &Stream,
        layer: u16,
        role: Role,
        rows: u32,
        input: &DeviceBuf,
        output: (&mut DeviceBuf, Option<&mut DeviceBuf>),
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, role))
            .ok_or_else(|| error(format!("missing layer {layer} {role:?}")))?;
        if bank.interleaved {
            return Err(error(format!("layer {layer} {role:?} is interleaved: only the BF16 MLP reads it")));
        }
        let m = rows as usize;
        let n = bank.left + bank.right;
        let k = bank.k;
        let (first, second) = output;
        if !(1..=self.max_rows).contains(&m)
            || input.bytes() != m * k * 4
            || first.bytes() != m * bank.left * 4
            || second.as_ref().map(|buffer| buffer.bytes())
                != (bank.right > 0).then_some(m * bank.right * 4)
        {
            return Err(error(format!("invalid {role:?} projection extent")));
        }
        let mut bf16 = view(&self.scratch.bf16, m * k * 2);
        elementwise::narrow_f32_bf16_device(stream, input, &mut bf16, m * k).map_err(error)?;
        self.launch_bf16(stream, bank, m, &bf16)?;
        let result = view(&self.scratch.output, m * n * 2);
        if let Some(second) = second {
            r4_group_rows::widen_split_projection(
                stream,
                &result,
                first,
                second,
                rows,
                bank.left as u32,
                bank.right as u32,
            )
            .map_err(error)
        } else {
            r5_widen_on_decode_stream(stream, &result, first, m * n).map_err(error)
        }
    }

    pub(super) fn project_qkv_from_bf16(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        query: &mut DeviceBuf,
        kv: &mut DeviceBuf,
    ) -> Result<DeviceBuf> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::QkvA))
            .ok_or_else(|| error("missing QKV bank"))?;
        let m = rows as usize;
        if !(1..=self.max_rows).contains(&m)
            || input.bytes() != m * bank.k * 2
            || query.bytes() != m * bank.left * 4
            || kv.bytes() != m * bank.right * 4
            || bank.left + bank.right != QKV_PACKED
        {
            return Err(error("invalid BF16 QKV projection extent"));
        }
        self.launch_bf16(stream, bank, m, input)?;
        let output = view(&self.scratch.output, m * (bank.left + bank.right) * 2);
        r4_group_rows::widen_split_projection(
            stream,
            &output,
            query,
            kv,
            rows,
            bank.left as u32,
            bank.right as u32,
        )
        .map_err(error)?;
        Ok(output)
    }

    pub(super) fn project_qkv_packed_from_bf16(
        &self,
        stream: &Stream,
        layer: u16,
        input: &DeviceBuf,
    ) -> Result<DeviceBuf> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::QkvA))
            .ok_or_else(|| error("missing QKV bank"))?;
        if input.bytes() != bank.k * 2 || bank.left != Q_LORA || bank.right != KV_LORA {
            return Err(error("invalid packed BF16 decode QKV projection"));
        }
        self.launch_bf16(stream, bank, 1, input)?;
        Ok(view(&self.scratch.output, QKV_PACKED * 2))
    }

    pub(super) fn project_qkv_persistent_bf16_to(
        &self,
        stream: &Stream,
        layer: u16,
        input: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::QkvA))
            .ok_or_else(|| error("missing persistent QKV bank"))?;
        if input.bytes() != bank.k * 2
            || output.bytes() != QKV_PACKED * 2
            || bank.left != Q_LORA
            || bank.right != KV_LORA
        {
            return Err(error("invalid persistent BF16 QKV decode projection"));
        }
        self.launch_bf16_to(stream, &self.scratch, bank, 1, input, output)
    }

    pub(super) fn project_query_b_bf16_to(
        &self,
        stream: &Stream,
        layer: u16,
        input: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::QueryB))
            .ok_or_else(|| error("missing QueryB bank"))?;
        if input.bytes() != bank.k * 2
            || output.bytes() != bank.left * 2
            || bank.left != 64 * 256
            || bank.right != 0
        {
            return Err(error("invalid direct BF16 QueryB projection"));
        }
        self.launch_bf16_to(stream, &self.scratch, bank, 1, input, output)
    }

    /// Direct packed BF16 projections for the independently qualified capacity entry.
    /// The old one-row APIs and their exact geometry remain unchanged.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_capacity_bf16_to(
        &self,
        stream: &Stream,
        layer: u16,
        role: Role,
        rows: usize,
        input: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        let (n, k) = capacity_projection_geometry_with_limit(
            role,
            rows,
            input.bytes(),
            output.bytes(),
            self.max_rows,
        )?;
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, role))
            .ok_or_else(|| error("capacity projection bank is not cold-prepared"))?;
        let expected_split = if role == Role::QkvA {
            (Q_LORA, KV_LORA)
        } else {
            (n, 0)
        };
        if (bank.left, bank.right) != expected_split || bank.k != k {
            return Err(error(
                "capacity projection role and actual checkpoint bank disagree",
            ));
        }
        self.launch_bf16_to(stream, &self.scratch, bank, rows, input, output)
    }

    pub(super) fn project_query_b_from_bf16(
        &self,
        stream: &Stream,
        layer: u16,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::QueryB))
            .ok_or_else(|| error("missing QueryB bank"))?;
        if input.bytes() != bank.k * 2 || output.bytes() != bank.left * 4 || bank.right != 0 {
            return Err(error("invalid BF16 QueryB projection extent"));
        }
        self.launch_bf16(stream, bank, 1, input)?;
        let result = view(&self.scratch.output, bank.left * 2);
        r5_widen_on_decode_stream(stream, &result, output, bank.left).map_err(error)
    }

    pub(super) fn project_attention_contribution(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &DeviceBuf,
        input_bf16: bool,
    ) -> Result<()> {
        self.check_stream(stream)?;
        let bank = self
            .bank
            .get(&(layer, Role::AttentionOut))
            .ok_or_else(|| error("missing output projection bank"))?;
        let m = rows as usize;
        let input_width = if input_bf16 { 2 } else { 4 };
        if !(1..=self.max_rows).contains(&m)
            || input.bytes() != m * bank.k * input_width
            || output.bytes() != m * bank.left * 2
            || bank.right != 0
        {
            return Err(error("invalid BF16 attention contribution extent"));
        }
        if input_bf16 {
            return self.launch_bf16_to(stream, &self.scratch, bank, m, input, output);
        }
        let mut bf16 = view(&self.scratch.bf16, m * bank.k * 2);
        elementwise::narrow_f32_bf16_device(stream, input, &mut bf16, m * bank.k).map_err(error)?;
        self.launch_bf16_to(stream, &self.scratch, bank, m, &bf16, output)
    }

    fn launch_bf16(
        &self,
        stream: &Stream,
        bank: &Weight,
        m: usize,
        bf16: &DeviceBuf,
    ) -> Result<()> {
        self.launch_bf16_to(stream, &self.scratch, bank, m, bf16, &self.scratch.output)
    }

    fn launch_bf16_to(
        &self,
        stream: &Stream,
        scratch: &Scratch,
        bank: &Weight,
        m: usize,
        bf16: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        self.launch_bf16_quantizing(stream, (&scratch.fp8, &scratch.scale), bank, m, bf16, output)
    }

    /// Quantize `bf16` into `quant` (FP8 rows, scales) and run the projection from it.
    fn launch_bf16_quantizing(
        &self,
        stream: &Stream,
        quant: (&DeviceBuf, &DeviceBuf),
        bank: &Weight,
        m: usize,
        bf16: &DeviceBuf,
        output: &DeviceBuf,
    ) -> Result<()> {
        let n = bank.left + bank.right;
        let operands = [
            raw(bf16),
            raw(quant.0),
            raw(quant.1),
            raw(&bank.weight),
            raw(&bank.scales),
            raw(output),
        ];
        let status = unsafe {
            (self.launch)(
                self.quant,
                self.gemm,
                self.set_stream,
                stream.as_raw(),
                &operands,
                self.rank,
                m as i64,
                n as i64,
                bank.k as i64,
            )
        };
        if status != 0 {
            return Err(error(format!(
                "FP8 projection {m}x{n}x{} returned {status}",
                bank.k
            )));
        }
        Ok(())
    }

    /// Keep the packed GateUp, upstream SwiGLU and Down handoff in BF16.
    pub(super) fn project_bf16_mlp(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        input_bf16: bool,
    ) -> Result<()> {
        self.check_stream(stream)?;
        self.project_mlp_on(
            stream,
            &self.scratch,
            layer,
            rows,
            input,
            output,
            input_bf16,
            false,
            None,
        )
    }

    /// [`Self::project_bf16_mlp`] with the down projection written as BF16 into
    /// `output` (no widening). `output` may alias `input`: only the gate/up GEMM reads it.
    pub(super) fn project_bf16_mlp_to_bf16(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        input_bf16: bool,
    ) -> Result<()> {
        self.check_stream(stream)?;
        self.project_mlp_on(
            stream,
            &self.scratch,
            layer,
            rows,
            input,
            output,
            input_bf16,
            true,
            None,
        )
    }

    /// [`Self::project_bf16_mlp_to_bf16`] with the gate/up input quantized into
    /// `frame` (FP8 rows, UE8M0 scales MN-major with rows padded to 4) instead of the private
    /// scratch, so the MoE dispatch of the same rows reads it without quantizing again.
    pub(super) fn project_bf16_mlp_to_bf16_quantizing_into(
        &self,
        stream: &Stream,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        frame: (&DeviceBuf, &DeviceBuf),
    ) -> Result<()> {
        self.check_stream(stream)?;
        let m = rows as usize;
        let (fp8, scales) = frame;
        if fp8.bytes() < m * HIDDEN || scales.bytes() < (HIDDEN / 512) * m.div_ceil(4) * 4 * 4 {
            return Err(error("MoE input frame is smaller than the quantized rows"));
        }
        self.project_mlp_on(
            stream,
            &self.scratch,
            layer,
            rows,
            input,
            output,
            true,
            true,
            Some(frame),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn project_mlp_on(
        &self,
        stream: &Stream,
        scratch: &Scratch,
        layer: u16,
        rows: u32,
        input: &DeviceBuf,
        output: &mut DeviceBuf,
        input_bf16: bool,
        output_bf16: bool,
        gate_up_quant: Option<(&DeviceBuf, &DeviceBuf)>,
    ) -> Result<()> {
        let activation = self
            .activation
            .as_ref()
            .ok_or_else(|| error("BF16 activation is not prepared"))?;
        let up = self
            .bank
            .get(&(layer, Role::GateUp))
            .ok_or_else(|| error("missing fused GateUp"))?;
        let down = self
            .bank
            .get(&(layer, Role::Down))
            .ok_or_else(|| error("missing Down"))?;
        let _ = activation.entry_for(up)?;
        let m = rows as usize;
        let width = up.left;
        if !(1..=self.max_rows).contains(&m)
            || width != up.right
            || width != down.k
            || down.left != up.k
            || down.right != 0
            || input.bytes() != m * up.k * (if input_bf16 { 2 } else { 4 })
            || output.bytes() != m * down.left * (if output_bf16 { 2 } else { 4 })
        {
            return Err(error("invalid BF16 MLP geometry"));
        }
        let bf16 = if input_bf16 {
            view(input, m * up.k * 2)
        } else {
            let mut converted = view(&scratch.bf16, m * up.k * 2);
            elementwise::narrow_f32_bf16_device(stream, input, &mut converted, m * up.k)
                .map_err(error)?;
            converted
        };
        let quant = gate_up_quant.unwrap_or((&scratch.fp8, &scratch.scale));
        if gate_up_quant.is_some() && up.k != HIDDEN {
            return Err(error("only a hidden-width gate/up input can feed the MoE frame"));
        }
        self.launch_bf16_quantizing(stream, quant, up, m, &bf16, &scratch.output)?;
        let mut activated = view(&scratch.bf16, m * width * 2);
        if up.interleaved {
            glm53f_kernels::glm53f::flash_ops::swiglu_clamped_interleaved_bf16(
                stream,
                &scratch.output,
                &mut activated,
                m,
                width,
                crate::flash_contract::SWIGLU_LIMIT,
            )
            .map_err(error)?;
        } else {
            glm53f_kernels::glm53f::flash_ops::swiglu_clamped_bf16(
                stream,
                &scratch.output,
                &mut activated,
                m,
                width,
                crate::flash_contract::SWIGLU_LIMIT,
            )
            .map_err(error)?;
        }
        if output_bf16 {
            return self.launch_bf16_to(stream, scratch, down, m, &activated, output);
        }
        self.launch_bf16_to(stream, scratch, down, m, &activated, &scratch.output)?;
        let result = view(&scratch.output, m * down.left * 2);
        r5_widen_on_decode_stream(stream, &result, output, m * down.left).map_err(error)
    }
}

#[cfg(test)]
fn capacity_projection_geometry(
    role: Role,
    rows: usize,
    input_bytes: usize,
    output_bytes: usize,
) -> Result<(usize, usize)> {
    capacity_projection_geometry_with_limit(role, rows, input_bytes, output_bytes, MAX_ROWS)
}
fn capacity_projection_geometry_with_limit(
    role: Role,
    rows: usize,
    input_bytes: usize,
    output_bytes: usize,
    max_rows: usize,
) -> Result<(usize, usize)> {
    let (n, k) = match role {
        Role::QkvA => (QKV_PACKED, HIDDEN),
        Role::QueryB => (16384, Q_LORA),
        Role::IndexQuery => (4096, Q_LORA),
        _ => {
            return Err(error(
                "this role is outside the direct capacity projection interface",
            ));
        }
    };
    if !(1..=crate::serving_batch::MAX_STEP_ROWS).contains(&max_rows)
        || !(1..=max_rows).contains(&rows)
        || input_bytes != rows * k * 2
        || output_bytes != rows * n * 2
    {
        return Err(error(
            "direct capacity BF16 projection extent refused before launch",
        ));
    }
    Ok((n, k))
}

fn drain_or_abort(stream: &Stream) {
    if sync_kernel_writes(stream, "native packed dense projection storage").is_err() {
        eprintln!("r5-native-dense: completion is unknown; aborting with owners live");
        std::process::abort();
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // The rank actor owns every submission. The Arc preserves the actual stream
        // even when an enclosing prepare call still holds its mutex on this actor.
        let _keep_stream = &self.stream;
        let stream = Stream::from_raw(self.pointer as Raw);
        if self.check_stream(&stream).is_err() {
            eprintln!("r5-native-dense: foreign actor attempted projection retirement");
            std::process::abort();
        }
        drain_or_abort(&stream);
        if let Some(shared) = &self.shared {
            drain_or_abort(&shared.stream);
        }
    }
}

#[cfg(test)]
mod capacity_projection_tests {
    #[test]
    fn explicit_large_projection_extents_preserve_the_legacy_65_row_rejection() {
        for (role, n, k) in [
            (super::Role::QkvA, super::QKV_PACKED, super::HIDDEN),
            (super::Role::QueryB, 16384, super::Q_LORA),
            (super::Role::IndexQuery, 4096, super::Q_LORA),
        ] {
            for rows in [65usize, 127, 128, 1023, 1024] {
                assert_eq!(
                    super::capacity_projection_geometry_with_limit(
                        role,
                        rows,
                        rows * k * 2,
                        rows * n * 2,
                        1024
                    )
                    .unwrap(),
                    (n, k)
                );
                assert!(
                    super::capacity_projection_geometry(role, rows, rows * k * 2, rows * n * 2)
                        .is_err()
                );
                assert!(
                    super::capacity_projection_geometry_with_limit(
                        role,
                        rows,
                        rows * k * 2 - 2,
                        rows * n * 2,
                        1024
                    )
                    .is_err()
                );
            }
            assert!(
                super::capacity_projection_geometry_with_limit(
                    role,
                    1025,
                    1025 * k * 2,
                    1025 * n * 2,
                    1024
                )
                .is_err()
            );
        }
    }
    use super::*;
    #[test]
    fn direct_roles_preserve_checkpoint_axes_and_exact_bf16_row_extents() {
        for (role, n, k) in [
            (Role::QkvA, QKV_PACKED, HIDDEN),
            (Role::QueryB, 16384, Q_LORA),
            (Role::IndexQuery, 4096, Q_LORA),
        ] {
            for rows in 1..=64 {
                assert_eq!(
                    capacity_projection_geometry(role, rows, rows * k * 2, rows * n * 2).unwrap(),
                    (n, k)
                );
                for (input, output) in [
                    (rows * k * 4, rows * n * 2),
                    (rows * k * 2, rows * n * 4),
                    (rows * k * 2 - 1, rows * n * 2),
                    (rows * k * 2, rows * n * 2 - 1),
                ] {
                    assert!(capacity_projection_geometry(role, rows, input, output).is_err());
                }
            }
            assert!(capacity_projection_geometry(role, 0, 0, 0).is_err());
            assert!(capacity_projection_geometry(role, 65, 65 * k * 2, 65 * n * 2).is_err());
            assert!(capacity_projection_geometry(role, usize::MAX, 0, 0).is_err());
        }
        for role in [Role::KvB, Role::AttentionOut, Role::GateUp, Role::Down] {
            assert!(capacity_projection_geometry(role, 1, 6144 * 2, 6144 * 2).is_err());
        }
    }
}
