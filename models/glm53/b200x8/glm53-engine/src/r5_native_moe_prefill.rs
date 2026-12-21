//! Non-expanded DeepEP prefill using the qualified SGLang permutation kernels.
use super::*;
use std::path::PathBuf;

#[repr(C)]
struct Ops {
    dispatch: Raw,
    combine: Raw,
    set_stream: Raw,
    quant: Raw,
    grouped: Raw,
    silu: Raw,
    init: [Raw; 2],
    scatter: [Raw; 9],
    gather: [Raw; 3],
    /// Asynchronous combine: `r10_ep_combine_async` (null when the transport lacks it).
    combine_async: Raw,
}

type Submit = unsafe extern "C" fn(
    *const Ops,
    Raw,
    i32,
    Raw,
    u64,
    i64,
    Raw,
    *const Matrix,
    *const Matrix,
    *const [Raw; 4],
    *const [Raw; 15],
    *mut Matrix,
    *mut LayerError,
) -> i32;

/// `r10_moe_prefill_quantized_on_stream`, the rows already quantized into the frame.
type SubmitQuantized = unsafe extern "C" fn(
    *const Ops,
    Raw,
    i32,
    Raw,
    u64,
    i64,
    *const Matrix,
    *const Matrix,
    *const [Raw; 4],
    *const [Raw; 15],
    *mut Matrix,
    *mut LayerError,
) -> i32;

/// `r10_moe_prefill_quantized_async_on_stream`, the combine left running on the
/// communication stream with the given SM count.
type SubmitQuantizedAsync = unsafe extern "C" fn(
    *const Ops,
    Raw,
    i32,
    Raw,
    u64,
    i64,
    *const Matrix,
    *const Matrix,
    *const [Raw; 4],
    *const [Raw; 15],
    *mut Matrix,
    *mut LayerError,
    i32,
) -> i32;
/// `r10_ep_combine_wait`: the compute stream waits for the asynchronous combine.
type CombineWait = unsafe extern "C" fn(Raw, Raw, u64) -> i32;
/// `r10_moe_prefill_interleaved_on_stream`: the three entries above for a bank whose gate/up
/// weight rows are interleaved in runs of 8 (BF16 rows, or null for rows already quantized
/// into the frame; a positive SM count leaves the combine running).
type SubmitInterleaved = unsafe extern "C" fn(
    *const Ops,
    Raw,
    i32,
    Raw,
    u64,
    i64,
    Raw,
    *const Matrix,
    *const Matrix,
    *const [Raw; 4],
    *const [Raw; 15],
    *mut Matrix,
    *mut LayerError,
    i32,
) -> i32;

pub(super) struct Prefill {
    _modules: [Module; 2],
    ops: Ops,
    launch: Submit,
    quantized: Option<SubmitQuantized>,
    asynchronous: Option<(SubmitQuantizedAsync, CombineWait)>,
    interleaved: Option<SubmitInterleaved>,
    extra: [DeviceBuf; 4],
    input: DeviceBuf,
    ids: DeviceBuf,
    routes: DeviceBuf,
}

/// Workspace slot 14 held the activation in BF16 until it was fused with its quantization. The
/// libraries with the interleaved entries, which came after that, check only that the pointer is set.
const UNUSED_SLOT_BYTES: usize = 256;

pub(super) struct Config {
    directory: PathBuf,
    manifest: Value,
}

impl Config {
    pub(super) fn requested() -> Result<Option<Self>> {
        let Some(directory) =
            std::env::var_os("GLM53_R5_NATIVE_PREFILL_MOE_DIR").map(PathBuf::from)
        else {
            return Ok(None);
        };
        let manifest = read_manifest(&directory)?;
        Ok(Some(Self {
            directory,
            manifest,
        }))
    }

    /// Rows per rank and step of the requested normal-capacity prefill bundle (its manifest's
    /// `normal_input_capacity`); the bundle's expert-aligned workspace must be the ledger's.
    pub(super) fn normal_input_capacity() -> Result<usize> {
        let config = Self::requested()?
            .ok_or_else(|| error("the normal-capacity profile requires its prefill bundle"))?;
        let input = config.manifest["normal_input_capacity"].as_u64().unwrap_or(0) as usize;
        if !(1024..=crate::serving_batch::MAX_STEP_ROWS).contains(&input)
            || !input.is_multiple_of(1024)
            || config.manifest["normal_grouped_capacity"].as_u64()
                != Some(budget::NORMAL_GROUPED as u64)
        {
            return Err(error("prefill bundle capacities differ from the workspace ledger"));
        }
        Ok(input)
    }

    pub(super) fn transport(&self) -> Result<Module> {
        module(&self.directory, &self.manifest, "libtransport.so")
    }

    pub(super) fn open(
        &self,
        transport: &Module,
        flat: &Module,
        geometry: budget::Geometry,
    ) -> Result<Prefill> {
        let lib = |leaf| module(&self.directory, &self.manifest, leaf);
        let kernel = |leaf: &str, entry| load_kernel(&self.directory, &self.manifest, leaf, entry);
        let layer = lib("libprefill.so")?;
        let activation = lib("libactivation.so")?;
        if geometry.normal_only {
            let input = symbol!(
                layer,
                "r5_prefill_token_capacity",
                unsafe extern "C" fn() -> i32
            );
            let grouped = symbol!(
                layer,
                "r5_prefill_group_capacity",
                unsafe extern "C" fn() -> i32
            );
            if unsafe { input() } != geometry.input as i32
                || unsafe { grouped() } != geometry.grouped as i32
            {
                return Err(error(
                    "prefill ABI capacity differs from the actual workspace ledger",
                ));
            }
        }

        let launch = symbol!(layer, "r5_moe_prefill_eager_on_stream", Submit);
        let quantized = layer
            .symbol(b"r10_moe_prefill_quantized_on_stream\0")
            .ok()
            .map(|raw| unsafe { std::mem::transmute::<Raw, SubmitQuantized>(raw) });
        let interleaved = layer
            .symbol(b"r10_moe_prefill_interleaved_on_stream\0")
            .ok()
            .map(|raw| unsafe { std::mem::transmute::<Raw, SubmitInterleaved>(raw) });
        let combine_async = transport.symbol(b"r10_ep_combine_async\0").unwrap_or(ptr::null_mut());
        let asynchronous = match (
            layer.symbol(b"r10_moe_prefill_quantized_async_on_stream\0"),
            transport.symbol(b"r10_ep_combine_wait\0"),
        ) {
            (Ok(submit), Ok(wait)) if !combine_async.is_null() => Some(unsafe {
                (
                    std::mem::transmute::<Raw, SubmitQuantizedAsync>(submit),
                    std::mem::transmute::<Raw, CombineWait>(wait),
                )
            }),
            _ => None,
        };
        let init = [
            kernel("init-aligned.cubin", b"_fwd_kernel_ep_scatter_psum_init\0")?,
            kernel("init-offset.cubin", b"_fwd_kernel_ep_scatter_psum_init\0")?,
        ];
        let mut scatter = [ptr::null_mut(); 9];
        for (index, image) in scatter.iter_mut().enumerate() {
            *image = kernel(
                &format!("scatter-{index}.cubin"),
                b"_fwd_kernel_ep_scatter_2\0",
            )?;
        }
        let mut gather = [ptr::null_mut(); 3];
        for (index, image) in gather.iter_mut().enumerate() {
            *image = kernel(&format!("gather-{index}.cubin"), b"_fwd_kernel_ep_gather\0")?;
        }
        let ops = Ops {
            dispatch: transport.symbol(b"r5_ep_dispatch_prefill\0")?,
            combine: transport.symbol(b"r5_ep_combine\0")?,
            set_stream: Module::process_symbol(b"TVMFFIEnvSetStream\0")?,
            quant: flat.symbol(b"__tvm_ffi_per_token_group_quant\0")?,
            grouped: Module::process_symbol(b"__tvm_ffi_m_grouped_fp8_fp4_gemm_nt_contiguous\0")?,
            silu: activation.symbol(b"__tvm_ffi_run_activation\0")?,
            init,
            scatter,
            gather,
            combine_async,
        };
        let mut input = alloc(HIDDEN * 4)?;
        let mut ids = alloc(TOP_K * 4)?;
        let mut routes = alloc(TOP_K * 4)?;
        input.write(0, &vec![0; HIDDEN * 4]).map_err(error)?;
        let distinct = (0..TOP_K as u32)
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        ids.write(0, &distinct).map_err(error)?;
        routes.write(0, &[0; TOP_K * 4]).map_err(error)?;
        Ok(Prefill {
            _modules: [layer, activation],
            ops,
            launch,
            quantized,
            asynchronous,
            interleaved,
            extra: [
                alloc(geometry.grouped * 4)?,
                alloc(LOCAL_EXPERTS * 4)?,
                alloc(geometry.received * TOP_K * 8)?,
                alloc(if interleaved.is_some() { UNUSED_SLOT_BYTES } else { geometry.grouped * INTERMEDIATE * 2 })?,
            ],
            input,
            ids,
            routes,
        })
    }
}

impl Prefill {
    pub(super) fn dummy(&self) -> (&DeviceBuf, &DeviceBuf, &DeviceBuf) {
        (&self.input, &self.ids, &self.routes)
    }

    /// The layer library accepts rows its caller already quantized into the frame.
    pub(super) fn accepts_quantized(&self) -> bool {
        self.quantized.is_some()
    }

    /// The layer and transport libraries can leave the combine running.
    pub(super) fn accepts_async_combine(&self) -> bool {
        self.asynchronous.is_some()
    }

    /// The layer library reads banks whose gate/up weight rows are interleaved in runs of 8.
    pub(super) fn accepts_interleaved(&self) -> bool {
        self.interleaved.is_some()
    }

    /// The layer library's `r10_dense_gemm_on_stream`: runs a callback with a stream made
    /// current for C10 and TVM (the stream DeepGEMM's tvm-ffi entries launch on).
    pub(super) fn stream_scope(&self) -> Result<Raw> {
        self._modules[0].symbol(b"r10_dense_gemm_on_stream\0")
    }

    /// The caller's scratch followed by this layer's own buffers.
    fn pointers(&self, scratch: &[Raw; 11]) -> [Raw; 15] {
        let mut pointers = [ptr::null_mut(); 15];
        pointers[..scratch.len()].copy_from_slice(scratch);
        for (slot, buffer) in pointers[scratch.len()..].iter_mut().zip(&self.extra) {
            *slot = raw(buffer);
        }
        pointers
    }

    /// The quantized prefill layer with its combine left on the communication
    /// stream (`sms` SMs); `wait` must follow before `result` is read.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_async(
        &self,
        session: &Session,
        rank: i32,
        stream: Raw,
        sequence: u64,
        rows: i64,
        ids: &Matrix,
        routes: &Matrix,
        weights: &[Raw; 4],
        scratch: &[Raw; 11],
        result: &mut Matrix,
        cause: &mut LayerError,
        sms: i32,
        interleaved: bool,
    ) -> i32 {
        let pointers = self.pointers(scratch);
        if interleaved {
            let Some(submit) = self.interleaved else {
                return -1;
            };
            return unsafe {
                submit(
                    &self.ops,
                    session.id as Raw,
                    rank,
                    stream,
                    sequence,
                    rows,
                    ptr::null_mut(),
                    ids,
                    routes,
                    weights,
                    &pointers,
                    result,
                    cause,
                    sms,
                )
            };
        }
        let Some((submit, _)) = self.asynchronous else {
            return -1;
        };
        unsafe {
            submit(
                &self.ops,
                session.id as Raw,
                rank,
                stream,
                sequence,
                rows,
                ids,
                routes,
                weights,
                &pointers,
                result,
                cause,
                sms,
            )
        }
    }

    pub(super) fn wait(&self, session: &Session, stream: Raw, sequence: u64) -> i32 {
        match self.asynchronous {
            Some((_, wait)) => unsafe { wait(session.id as Raw, stream, sequence) },
            None => -1,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit(
        &self,
        session: &Session,
        rank: i32,
        stream: Raw,
        sequence: u64,
        rows: i64,
        bf16: Option<&DeviceBuf>,
        ids: &Matrix,
        routes: &Matrix,
        weights: &[Raw; 4],
        scratch: &[Raw; 11],
        result: &mut Matrix,
        cause: &mut LayerError,
        interleaved: bool,
    ) -> i32 {
        let pointers = self.pointers(scratch);
        if interleaved {
            let Some(submit) = self.interleaved else {
                return -1;
            };
            return unsafe {
                submit(
                    &self.ops,
                    session.id as Raw,
                    rank,
                    stream,
                    sequence,
                    rows,
                    bf16.map_or(ptr::null_mut(), raw),
                    ids,
                    routes,
                    weights,
                    &pointers,
                    result,
                    cause,
                    0,
                )
            };
        }
        match (bf16, self.quantized) {
            (Some(bf16), _) => unsafe {
                (self.launch)(
                    &self.ops,
                    session.id as Raw,
                    rank,
                    stream,
                    sequence,
                    rows,
                    raw(bf16),
                    ids,
                    routes,
                    weights,
                    &pointers,
                    result,
                    cause,
                )
            },
            (None, Some(quantized)) => unsafe {
                quantized(
                    &self.ops,
                    session.id as Raw,
                    rank,
                    stream,
                    sequence,
                    rows,
                    ids,
                    routes,
                    weights,
                    &pointers,
                    result,
                    cause,
                )
            },
            (None, None) => -1,
        }
    }
}
