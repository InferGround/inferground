//! Pinned SGLang/DeepGEMM FP8 attention output reduction.
use super::{
    pro_flashmla_v4_bridge::Library, pro_ops::ProOperatorOwner, DeviceBuf,
    ProBf16Activation, ProCheckpoint, ProPackedArtifact, ProWoaFp8, Result,
};
use std::{ffi::{c_int, c_void}, ptr::{null_mut, NonNull}};

const STREAM: *mut c_void = 2usize as *mut c_void;
const GROUPS: usize = ProWoaFp8::GROUPS;
const K: usize = ProWoaFp8::K;
const N: usize = ProWoaFp8::N;

#[derive(Clone, Copy)]
pub struct ProWoaFp8Artifacts<'a> {
    pub quant: ProPackedArtifact<'a>,
    pub launch: ProPackedArtifact<'a>,
    pub cubin: ProPackedArtifact<'a>,
}

#[repr(C)]
struct QuantShape {
    rows: u32,
    input_row_stride_bf16: u32,
}

#[repr(C)]
struct QuantBuffers {
    input: *const c_void,
    codes: *mut c_void,
    scales: *mut c_void,
}

#[repr(C)]
struct Span {
    data: *mut c_void,
    bytes: u64,
}
impl From<&DeviceBuf> for Span {
    fn from(value: &DeviceBuf) -> Self {
        Self { data: value.ptr() as *mut c_void, bytes: value.bytes() as u64 }
    }
}

#[repr(C)]
struct BmmBuffers {
    a: Span,
    sa: Span,
    b: Span,
    sb: Span,
    d: Span,
}

type Quant = unsafe extern "C" fn(*const QuantShape, *const QuantBuffers, *mut c_void) -> c_int;
type Open = unsafe extern "C" fn(*mut *mut c_void, *const c_void, usize) -> c_int;
type Launch = unsafe extern "C" fn(*mut c_void, u32, *const BmmBuffers, *mut c_void) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void) -> c_int;

/// R3-2b (`IG_PRO_R3_ROPE_WOA=1`, default off): the attention output reaches
/// WoA un-rotated and the activation quant applies the inverse RoPE itself
/// (`ig_kernels::pro_r3_rope_woa`), byte-identical codes and scales without the
/// separate in-place rotation pass.
pub(in crate::real) fn r3_rope_woa_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("IG_PRO_R3_ROPE_WOA").as_deref() == Ok("1"))
}

/// The inverse RoPE operands an un-rotated WoA input needs.
pub(in crate::real) struct WoaRope<'a> {
    pub(in crate::real) rotary: &'a DeviceBuf,
    pub(in crate::real) rotary_rows: usize,
    pub(in crate::real) positions: &'a DeviceBuf,
}

fn status(code: c_int, stage: &str) -> Result<()> {
    if code == 0 { Ok(()) } else { Err(format!("Pro FP8 WoA {stage} CUDA status {code}").into()) }
}

pub(super) struct ProWoaFp8Runtime {
    module: NonNull<c_void>,
    full_prefill: bool,
    owner: ProOperatorOwner,
    quant: Quant,
    launch: Launch,
    close: Close,
    _quant_library: Library,
    _launch_library: Library,
}

impl ProWoaFp8Runtime {
    pub(super) fn open(artifacts: ProWoaFp8Artifacts<'_>, device: i32, reserve: u64) -> Result<Self> {
        Self::open_for_rows(artifacts, device, reserve, false)
    }

    pub(super) fn open_full_prefill(
        artifacts: ProWoaFp8Artifacts<'_>, device: i32, reserve: u64,
    ) -> Result<Self> {
        Self::open_for_rows(artifacts, device, reserve, true)
    }

    fn open_for_rows(
        artifacts: ProWoaFp8Artifacts<'_>, device: i32, reserve: u64, full_prefill: bool,
    ) -> Result<Self> {
        let owner = ProOperatorOwner::new(device, reserve)?;
        for artifact in [artifacts.quant, artifacts.launch, artifacts.cubin] {
            artifact.verify()?;
        }
        let quant_library = Library::open(artifacts.quant.path)?;
        let launch_library = Library::open(artifacts.launch.path)?;
        let quant: Quant = unsafe { std::mem::transmute(quant_library.symbol(c"ds_pro_wo_a_quant_on_stream")?.as_ptr()) };
        let open: Open = unsafe { std::mem::transmute(launch_library.symbol(c"ds_pro_wo_a_bmm_open")?.as_ptr()) };
        let launch: Launch = unsafe { std::mem::transmute(launch_library.symbol(c"ds_pro_wo_a_bmm_enqueue")?.as_ptr()) };
        let close: Close = unsafe { std::mem::transmute(launch_library.symbol(c"ds_pro_wo_a_bmm_close")?.as_ptr()) };
        let cubin = std::fs::read(artifacts.cubin.path)?;
        let mut module = null_mut();
        status(unsafe { open(&mut module, cubin.as_ptr().cast(), cubin.len()) }, "module open")?;
        let module = NonNull::new(module).ok_or("Pro FP8 WoA module missing")?;
        Ok(Self { module, full_prefill, owner, quant, launch, close, _quant_library: quant_library, _launch_library: launch_library })
    }

    pub(super) fn load_weight(&self, checkpoint: &ProCheckpoint, layer: usize) -> Result<ProWoaFp8Weight> {
        self.owner.check()?;
        let mut host = checkpoint.read_woa_fp8(layer)?;
        // R3 FP4 accuracy simulation: per-128 scales are [16 groups][8 words][1024 rows].
        if crate::real::pro_r3_fp4_sim::wants("wo_a") && crate::real::pro_r3_fp4_sim::covers_layer(layer) {
            let stats = crate::real::pro_r3_fp4_sim::simulate(
                &mut host.weight, &mut host.sf_packed, GROUPS * N, K,
                |row, block| ((row / N) * (K / 128 / 4) + block / 4) * N + row % N,
            )?;
            crate::real::pro_r3_fp4_sim::record(stats);
        }
        let scales = super::packed_sf_bytes(&host.sf_packed);
        self.owner.budget((host.weight.len() + scales.len()) as u64)?;
        Ok(ProWoaFp8Weight {
            weight: upload(&host.weight)?,
            scales: upload(&scales)?,
        })
    }

    pub(super) fn apply(&self, input: &ProBf16Activation, weight: &ProWoaFp8Weight) -> Result<ProBf16Activation> {
        self.owner.check()?;
        input.owner.check()?;
        let rows = input.rows;
        let [codes_bytes, _, output_bytes] = self.extents(rows)?;
        if input.cols != GROUPS * K || input.data.bytes() != 2 * codes_bytes ||
            input.data.device() != self.owner.device || input.data.is_pinned() {
            return Err("Pro FP8 WoA needs exact resident BF16 input rows".into());
        }
        // A packed span aggregate's 256 / 512 rows run as 128-row chunks
        // (the pinned launch library selects M up to 128, and 1024); each row's result
        // lands in its own output row.
        let chunk = if !self.full_prefill && matches!(rows, 256 | 512) { 128 } else { rows };
        let [codes_bytes, scales_bytes, _] = self.extents(chunk)?;
        self.owner.budget((codes_bytes + scales_bytes + output_bytes) as u64)?;
        let mut codes = allocate(codes_bytes)?;
        let mut scales = allocate(scales_bytes)?;
        let mut output = allocate(output_bytes)?;
        let launch = if chunk == rows {
            unsafe { self.enqueue(input, weight, &mut codes, &mut scales, &mut output, STREAM, None) }
        } else {
            let (input_row, output_row) = (GROUPS * K * 2, GROUPS * N * 2);
            (0..rows / chunk).try_for_each(|index| {
                let first = index * chunk;
                // Row views of the exact input and output allocations, live to the drain below.
                let rows_in = ProBf16Activation {
                    data: DeviceBuf::from_dev_ptr(
                        unsafe { input.data.ptr().cast::<u8>().add(first * input_row) }.cast_mut().cast(),
                        chunk * input_row,
                    ),
                    rows: chunk, cols: GROUPS * K, owner: self.owner.child(),
                };
                let mut rows_out = DeviceBuf::from_dev_ptr(output.ptr_mut_at(first * output_row), chunk * output_row);
                unsafe { self.enqueue(&rows_in, weight, &mut codes, &mut scales, &mut rows_out, STREAM, None) }
            })
        };
        // H2a: the codes, scales and input rows go back to the stream-ordered pool behind the
        // queued launches (the launchers pass their arguments by value), so a queued varlen
        // layer needs no drain; elsewhere this drains as before.
        let drain = crate::real::pro_packed_attention::varlen::layer_drain(launch.is_err());
        launch?;
        drain?;
        Ok(ProBf16Activation { data: output, rows, cols: GROUPS * N, owner: self.owner.child() })
    }

    /// The caller lends the finished FlashMLA query allocation. Only the
    /// callback may consume the temporary BF16 WoA result.
    /// With `rope`, `input` is the un-rotated attention output (R3-2b).
    pub(super) fn with_full_prefill_output<T>(
        &self,
        input: &ProBf16Activation,
        weight: &ProWoaFp8Weight,
        query_scratch: &mut DeviceBuf,
        rope: Option<&WoaRope<'_>>,
        finish: impl FnOnce(&ProBf16Activation) -> Result<T>,
    ) -> Result<T> {
        self.owner.check()?;
        input.owner.check()?;
        if !self.full_prefill || input.cols != GROUPS * K
            || [input.buffer(), &*query_scratch].into_iter().any(|buffer| {
                buffer.device() != self.owner.device || buffer.is_pinned()
            })
        {
            return Err("Pro full prefill WoA needs resident attention and query allocations".into());
        }
        let layout = full_prefill_query_layout(
            input.rows, input.buffer().ptr() as usize, input.buffer().bytes(),
            query_scratch.ptr() as usize, query_scratch.bytes(),
        )?;
        let spans = layout.map(|(offset, bytes)| Span {
            data: query_scratch.ptr_mut_at(offset), bytes: bytes as u64,
        });
        let output_ptr = spans[2].data;
        let output_bytes = spans[2].bytes as usize;
        // All spans are disjoint views of the still-borrowed query allocation.
        let launch = unsafe { self.enqueue_spans(input, weight, spans, rope, STREAM) };
        let drain = crate::real::pro_ops::prefill_drain();
        launch?;
        drain?;
        let output = ProBf16Activation {
            data: DeviceBuf::from_dev_ptr(output_ptr, output_bytes),
            rows: input.rows, cols: GROUPS * N, owner: self.owner.child(),
        };
        finish(&output)
    }

    fn extents(&self, rows: usize) -> Result<[usize; 3]> {
        if self.full_prefill {
            full_extents(rows)
        } else {
            extents(rows)
        }
    }

    /// The caller keeps every buffer and both runtime/weight owners through
    /// completion and any graph lifetime. With `rope`, `input` is the
    /// un-rotated attention output (R3-2b).
    pub(super) unsafe fn enqueue(
        &self, input: &ProBf16Activation, weight: &ProWoaFp8Weight,
        codes: &mut DeviceBuf, scales: &mut DeviceBuf, output: &mut DeviceBuf,
        stream: *mut c_void, rope: Option<&WoaRope<'_>>,
    ) -> Result<()> {
        self.owner.check()?;
        input.owner.check()?;
        let rows = input.rows;
        let [a, sa, d] = self.extents(rows)?;
        if input.cols != GROUPS * K || stream.is_null()
            || [(input.buffer(), 2 * a), (&*codes, a), (&*scales, sa), (&*output, d)]
                .into_iter().any(|(buf, bytes)| {
                    buf.bytes() != bytes || buf.is_pinned() || buf.device() != self.owner.device
                })
        {
            return Err("Pro FP8 WoA enqueue requires exact resident operands and a stream".into());
        }
        let spans = [(&*codes).into(), (&*scales).into(), (&*output).into()];
        unsafe { self.enqueue_spans(input, weight, spans, rope, stream) }
    }

    /// Input and spans must have passed the caller's geometry and device checks
    /// and stay live on this stream until the caller has drained it.
    unsafe fn enqueue_spans(
        &self, input: &ProBf16Activation, weight: &ProWoaFp8Weight, [a, sa, d]: [Span; 3],
        rope: Option<&WoaRope<'_>>, stream: *mut c_void,
    ) -> Result<()> {
        let rows = input.rows as u32;
        if let Some(rope) = rope {
            // Non-owning views of the caller's code and scale spans.
            let mut codes = DeviceBuf::from_dev_ptr(a.data, a.bytes as usize);
            let mut scales = DeviceBuf::from_dev_ptr(sa.data, sa.bytes as usize);
            unsafe {
                ig_kernels::pro_r3_rope_woa::enqueue(
                    input.buffer(), GROUPS * K, &mut codes, &mut scales, rope.rotary, rope.rotary_rows,
                    rope.positions, input.rows, true, stream,
                )
            }?;
        } else {
            let shape = QuantShape { rows, input_row_stride_bf16: (GROUPS * K) as u32 };
            let quant = QuantBuffers { input: input.buffer().ptr(), codes: a.data, scales: sa.data };
            status(unsafe { (self.quant)(&shape, &quant, stream) }, "activation quantization")?;
        }
        let buffers = BmmBuffers { a, sa, b: (&weight.weight).into(), sb: (&weight.scales).into(), d };
        status(unsafe { (self.launch)(self.module.as_ptr(), rows, &buffers, stream) }, "BMM launch")
    }
}

impl Drop for ProWoaFp8Runtime {
    fn drop(&mut self) {
        if self.owner.check().is_ok() {
            unsafe { (self.close)(self.module.as_ptr()) };
        }
    }
}

pub(super) struct ProWoaFp8Weight {
    weight: DeviceBuf,
    scales: DeviceBuf,
}

impl ProWoaFp8Weight {
    /// (FP8 `[16 * 1024, 4096]` weight, per-128 packed UE8M0 scales `[16][8][1024]`).
    pub(super) fn buffers(&self) -> (&DeviceBuf, &DeviceBuf) {
        (&self.weight, &self.scales)
    }
}

fn allocate(bytes: usize) -> Result<DeviceBuf> {
    let out = DeviceBuf::alloc(bytes)?;
    if out.is_pinned() || out.device() != ig_kernels::get_device() {
        return Err("Pro FP8 WoA storage must be device resident".into());
    }
    Ok(out)
}
fn upload(bytes: &[u8]) -> Result<DeviceBuf> {
    let mut device = allocate(bytes.len())?;
    device.write(0, bytes)?;
    Ok(device)
}
pub(super) fn extents(rows: usize) -> Result<[usize; 3]> {
    if !crate::pro_schedule::DECODE_GRAPH_BUCKETS.contains(&rows) && !matches!(rows, 64 | 128 | 256 | 512 | 1024) {
        return Err("Pro FP8 WoA rows outside pinned B200 shapes".into());
    }
    Ok([rows * GROUPS * K, GROUPS * 8 * rows.div_ceil(4) * 4 * 4, rows * GROUPS * N * 2])
}

fn full_extents(rows: usize) -> Result<[usize; 3]> {
    if rows != 8192 {
        return Err("Pro full-prefill WoA requires 8192 rows".into());
    }
    Ok([rows * GROUPS * K, GROUPS * 8 * rows * 4, rows * GROUPS * N * 2])
}

fn full_prefill_query_layout(
    rows: usize, input: usize, input_bytes: usize, query: usize, query_bytes: usize,
) -> Result<[(usize, usize); 3]> {
    let [codes, scales, output] = full_extents(rows)?;
    let input_end = input.checked_add(input_bytes);
    let query_end = query.checked_add(query_bytes);
    if input == 0 || query == 0 || (input | query | codes | scales) % 16 != 0
        || input_bytes != 2 * codes || query_bytes != input_bytes
        || input_end.zip(query_end).is_none_or(|(a, q)| a > query && q > input)
        || codes + scales + output > query_bytes
    {
        return Err("Pro full prefill WoA input and query spans are incompatible".into());
    }
    Ok([(0, codes), (codes, scales), (codes + scales, output)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn woa_fp8_exact_bmm_extents() {
        assert_eq!(extents(1).unwrap(), [65536, 2048, 32768]);
        assert_eq!(extents(32).unwrap(), [2097152, 16384, 1048576]);
        assert_eq!(extents(128).unwrap(), [8388608, 65536, 4194304]);
        assert_eq!(extents(1024).unwrap(), [67108864, 524288, 33554432]);
        for m in crate::pro_schedule::DECODE_GRAPH_BUCKETS {
            assert_eq!(extents(m).unwrap(), [m * 65536, m.div_ceil(4) * 2048, m * 32768]);
        }
        for m in [0, 3, 17, 25, 129, 1023, 1025, 8192] { assert!(extents(m).is_err()); }
        assert!(full_extents(1024).is_err());
        assert_eq!(full_extents(8192).unwrap(), [512 << 20, 4 << 20, 256 << 20]);
    }

    #[test]
    fn full_woa_query_workspace_requires_exact_disjoint_spans() {
        let extent = 1 << 30;
        let input = 2 * extent;
        let query = 4 * extent;
        let layout = [(0, 512 << 20), (512 << 20, 4 << 20), (516 << 20, 256 << 20)];
        assert_eq!(full_prefill_query_layout(8192, input, extent, query, extent).unwrap(), layout);
        assert_eq!(full_prefill_query_layout(8192, query, extent, input, extent).unwrap(), layout);
        assert_eq!(
            full_prefill_query_layout(8192, input, extent, input + extent, extent).unwrap(), layout,
        );
        for (rows, input, in_bytes, query, q_bytes) in [
            (8191, input, extent, query, extent),
            (8192, input, extent - 16, query, extent),
            (8192, input, extent, query, extent + 16),
            (8192, 0, extent, query, extent),
            (8192, input, extent, query + 8, extent),
            (8192, input, extent, input, extent),
            (8192, input, extent, input + extent - 16, extent),
            (8192, input, extent, usize::MAX - 15, extent),
        ] {
            assert!(full_prefill_query_layout(rows, input, in_bytes, query, q_bytes).is_err());
        }
    }
}
