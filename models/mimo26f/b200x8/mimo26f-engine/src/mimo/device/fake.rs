//! The fake device: host memory, the competitor's signatures checked on every call, host stand-ins for
//! the arithmetic.
//!
//! A call frame is decoded from its marshalled C bytes (the `Any` values and the `DLTensor`s they point
//! to), as the callee would read it, and checked against the signature of the competitor function the
//! entry names (arity, argument kinds, dtypes, ranks, unit innermost stride, CUDA device, 16-byte
//! alignment, every tensor inside one allocation, no output overlapping an input unless the function
//! works in place). Then a stand-in runs: data movement where the competitor's result is pure movement
//! (KV store, copies, the residual add of the fused norm, `v * 0.707` which has one rounding), cheap
//! deterministic stand-ins elsewhere. A rehearsal through this device therefore produces the dump tree of
//! a GPU run with the GPU-only values replaced, and fails the oracle comparison from `ffn_in.0.x` on.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};

use super::accept::{fi_top_p_workspace_bytes, FI_ROW_STATES_BYTES};
use super::backend::{all_reduce_args, describe_call, ACTIVATION_SWIGLU, LOCAL_EXPERTS, ROUTED_EXPERTS, ROUTING_METHOD_TOPK, ROUTING_UNPACKED_PRECOMPUTED, TOP_K};
use super::fa4::FwdKey;
use super::ffi::{decode, Any, Arg, Dt, Frame, Seen, SeenTensor, TensorArg, DL_CUDA};
use super::rdv::Rendezvous;
use super::step_pool::{StepPool, FIRST_CHUNK};
use super::streams::{
    capture_stream_violation, capture_violation, eager_violation, env_alloc_role, stream_source, StreamPlan, StreamSource, Streams,
    ENGINE_STREAMS,
};
use super::{torch_alignment, BlasGemm, BlasOut, BlasReport, Comm, DevPtr, Device, Entry, RouterLaunch, Sampled};
use crate::mimo::layer0::{host_rmsnorm, HIDDEN, QK_DIM, ROPE_DIM};
use crate::mimo::mxfp8::quantize_row;
use crate::mimo::num::{bf16_to_f32, e4m3_to_f32, f32_to_bf16};
use crate::{Error, Result};

/// The type index the fake gives the `ffi.Array` objects it makes (`ffi.Array(None, None)` and the arrays
/// of [`Arg::IntArray`] / [`Arg::EmptyArray`]).
pub const FAKE_ARRAY_TYPE_INDEX: i32 = 70;
/// The type index of the tensor objects the fake makes for [`Arg::OwnedTensor`].
pub const FAKE_TENSOR_TYPE_INDEX: i32 = 71;
/// The type index of the fake communicator object.
pub const FAKE_COMM_TYPE_INDEX: i32 = 72;
const BASE: u64 = 0x7f10_0000_0000;
/// The largest KV pool the fake device keeps host bytes for (a rehearsal's small pools); larger pools are
/// virtual like the weights.
pub const FAKE_POOL_HOST_BYTES: usize = 64 << 20;

fn err(m: impl Into<String>) -> Error {
    Error::new(format!("fake device: {}", m.into()))
}

/// One argument of a competitor signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    None,
    Int,
    Float,
    Bool,
    Str,
    Object,
    Tensor(Dt, usize),
}

/// The competitor's signature of an entry (what its exported argument check accepts for layer 0).
pub fn signature(entry: Entry, split: bool) -> Vec<Kind> {
    use Kind::*;
    let bf = |n| Tensor(Dt::Bf16, n);
    match entry {
        Entry::RmsNorm => vec![bf(2), bf(1), bf(2), Int, Float],
        Entry::FusedAddRmsNorm => vec![bf(2), bf(2), bf(1), Int, Float],
        Entry::ActQuant => vec![bf(2), Tensor(Dt::E4m3, 2), Tensor(Dt::I32, 2)],
        Entry::Fp8Gemm => vec![
            Tensor(Dt::E4m3, 2),
            Tensor(Dt::I32, 2),
            Tensor(Dt::E4m3, 2),
            Tensor(Dt::I32, 2),
            bf(2),
            None,
            None,
            None,
            None,
            Str,
            Bool,
            None,
        ],
        Entry::Rope => vec![Tensor(Dt::I64, 1), bf(2), bf(2), Int, bf(2), Bool],
        Entry::RopeScaleStore => vec![bf(2), bf(2), bf(3), bf(3), bf(2), Tensor(Dt::I64, 1), Tensor(Dt::I64, 1), Float],
        Entry::VerifyTreeGreedy => {
            let l = Tensor(Dt::I64, 2);
            vec![Tensor(Dt::I32, 1), Tensor(Dt::I32, 2), Tensor(Dt::I32, 1), l, l, l, l, l]
        }
        Entry::TreeSampling => {
            let l = Tensor(Dt::I64, 2);
            let f3 = Tensor(Dt::F32, 3);
            vec![Tensor(Dt::I32, 1), Tensor(Dt::I32, 2), Tensor(Dt::I32, 1), l, l, l, l, Tensor(Dt::F32, 2), Tensor(Dt::F32, 1), f3, f3, Float, Float]
        }
        Entry::FiTopKRenorm => vec![Tensor(Dt::F32, 2), Tensor(Dt::F32, 2), Tensor(Dt::I32, 1), Int, Bool, Tensor(Dt::U8, 1)],
        Entry::FiTopPRenorm => vec![Tensor(Dt::F32, 2), Tensor(Dt::F32, 2), Tensor(Dt::F32, 1), Float, Bool, Tensor(Dt::U8, 1)],
        Entry::KvStore | Entry::KvStoreSwa => vec![bf(2), bf(2), bf(2), bf(2), Tensor(Dt::I64, 1), Int, Int],
        Entry::SiluAndMul => vec![bf(2), bf(2), Str],
        Entry::Mxfp8Quant(_) => vec![bf(2), Tensor(Dt::U8, 2), Tensor(Dt::U8, 1), Int, Int],
        Entry::FusedMoe => {
            let t = |dt, n| Tensor(dt, n);
            let mut v = vec![Int, None, t(Dt::I32, 2), t(Dt::F32, 2), None, t(Dt::E4m3, 2), t(Dt::E4m3, 2)];
            v.extend([t(Dt::U8, 3), t(Dt::E4m3, 3), None, None, None, None, None, t(Dt::U8, 3), t(Dt::E4m3, 3), None]);
            v.extend([t(Dt::F32, 1), t(Dt::F32, 1), t(Dt::F32, 1), None, Int, Int, Int, Int, Int, Int, Int, Int, Float]);
            v.extend([Int, Bool, Bool, Int, bf(2), Object, Bool, None, Object, Object, Bool, None, None]);
            v
        }
        Entry::RegisterCommunicator => vec![],
        Entry::AllReduce => vec![Object, Object, Str, None, Bool],
        Entry::Fa4Fwd(key) => {
            let (o, l) = if split { (Tensor(Dt::F32, 4), Tensor(Dt::F32, 3)) } else { (bf(3), Tensor(Dt::F32, 2)) };
            let swa = matches!(key, FwdKey::Swa262c3e50 | FwdKey::SwaE91f90fd);
            let (wl, wr, sink) = if swa { (Int, Int, bf(1)) } else { (None, None, None) };
            vec![
                bf(3),
                bf(4),
                bf(4),
                o,
                l,
                Float,
                Tensor(Dt::I32, 1),
                None,
                None,
                Tensor(Dt::I32, 1),
                Tensor(Dt::I32, 2),
                wl,
                wr,
                sink,
                None,
                None,
                Object,
                None,
                None,
                None,
                None,
            ]
        }
        Entry::Fa4Combine(_) => vec![
            Tensor(Dt::F32, 4),
            Tensor(Dt::F32, 3),
            bf(3),
            Tensor(Dt::F32, 2),
            Tensor(Dt::I32, 1),
            None,
            None,
            None,
            None,
        ],
    }
}

/// Arguments an entry writes (indices); the rest are read only.
fn outputs(entry: Entry) -> &'static [usize] {
    match entry {
        Entry::RmsNorm => &[2],
        Entry::FusedAddRmsNorm => &[0, 1],
        Entry::ActQuant => &[1, 2],
        Entry::Fp8Gemm => &[4],
        Entry::Rope => &[1, 2],
        Entry::RopeScaleStore => &[1, 2, 3],
        Entry::VerifyTreeGreedy => &[0, 1, 2],
        Entry::TreeSampling => &[0, 1, 2, 10],
        Entry::FiTopKRenorm | Entry::FiTopPRenorm => &[1, 5],
        Entry::KvStore | Entry::KvStoreSwa => &[2, 3],
        Entry::SiluAndMul => &[1],
        Entry::Mxfp8Quant(_) => &[1, 2],
        Entry::FusedMoe => &[34],
        Entry::RegisterCommunicator | Entry::AllReduce => &[],
        Entry::Fa4Fwd(_) => &[3, 4],
        Entry::Fa4Combine(_) => &[2, 3],
    }
}

/// An object the fake made for a call (or the communicator it holds).
#[derive(Clone, Debug)]
enum FakeObject {
    Ints(Vec<i64>),
    Tensor(TensorArg),
    Communicator,
}

/// One launch recorded while the fake captures its graph, run again on every replay.
#[derive(Clone, Debug)]
enum FakeOp {
    Call(Entry, Vec<Arg>),
    Copy2d { dst: DevPtr, dst_pitch: usize, src: DevPtr, src_pitch: usize, width: usize, rows: usize },
    Memset { dst: DevPtr, bytes: usize },
    Router(RouterLaunch),
    VScale { src: DevPtr, src_stride: usize, dst: DevPtr, rows: usize, cols: usize },
    Gemm(BlasGemm),
    Tgv { a: DevPtr, w: DevPtr, c: DevPtr, m: usize },
    AllReduce { input: DevPtr, out: DevPtr, elems: usize },
    ReduceScatterv { input: DevPtr, out: DevPtr, sizes: Vec<usize>, cols: usize },
    NcclAllReduce { buf: DevPtr, elems: usize },
    Widen { src: DevPtr, dst: DevPtr, elems: usize },
    Embed { table: DevPtr, vocab: usize, ids: DevPtr, rows: usize, clamped: DevPtr, out: DevPtr },
    DraftRows { logits: DevPtr, rows: usize, vocab: usize, select: DevPtr, n: usize, picked: DevPtr, probs: DevPtr, p: DevPtr, index: DevPtr },
    Rotate(super::RotateLaunch),
}

impl FakeOp {
    /// How the real launch finds its stream (the kit library's way for a TVM-FFI call; the custom
    /// all-reduce is one; everything else takes the device's stream as an argument).
    fn stream_source(&self) -> StreamSource {
        match self {
            FakeOp::Call(entry, _) => stream_source(&entry.role()).unwrap_or(StreamSource::TvmFfiEnv),
            FakeOp::AllReduce { .. } => stream_source("custom_all_reduce").unwrap_or(StreamSource::TvmFfiEnv),
            _ => StreamSource::Explicit,
        }
    }

    /// The real library allocates through TVM-FFI's environment allocator during this launch.
    fn env_allocates(&self) -> bool {
        match self {
            FakeOp::Call(entry, _) => env_alloc_role(&entry.role()),
            FakeOp::AllReduce { .. } => env_alloc_role("custom_all_reduce"),
            _ => false,
        }
    }

    fn label(&self) -> String {
        match self {
            FakeOp::Call(entry, _) => entry.role(),
            FakeOp::Copy2d { .. } => "copy_2d".into(),
            FakeOp::Memset { .. } => "memset".into(),
            FakeOp::Router(_) => "router".into(),
            FakeOp::VScale { .. } => "v_scale".into(),
            FakeOp::Gemm(_) => "cublas".into(),
            FakeOp::Tgv { .. } => "tgv".into(),
            FakeOp::AllReduce { .. } => "custom_all_reduce".into(),
            FakeOp::ReduceScatterv { .. } => "reduce_scatterv".into(),
            FakeOp::NcclAllReduce { .. } => "nccl_all_reduce".into(),
            FakeOp::Widen { .. } => "widen_bf16".into(),
            FakeOp::Embed { .. } => "embed_rows".into(),
            FakeOp::DraftRows { .. } => "draft_top1_rows".into(),
            FakeOp::Rotate(_) => "rotate_input_ids".into(),
        }
    }
}

/// The fake's collectives: the rank's rendezvous (every collective is a file exchange) and a counter that
/// names the exchanges.
struct FakeComm {
    rdv: Rendezvous,
    seq: u64,
    object: Any,
}

/// Host memory standing in for device memory.
#[derive(Default)]
pub struct FakeDevice {
    mem: BTreeMap<u64, Vec<u8>>,
    /// Weight allocations without host bytes (see [`FakeDevice::with_virtual_weights`]): base -> size.
    virt: BTreeMap<u64, usize>,
    virtual_weights: bool,
    next: u64,
    objects: BTreeMap<u64, FakeObject>,
    next_object: u64,
    comm: Option<FakeComm>,
    /// Every call, in order: (entry role, argument count).
    pub calls: Vec<(String, usize)>,
    /// The cuBLAS GEMMs seen.
    pub gemms: Vec<BlasGemm>,
    /// The tactics the fused MoE calls passed, in order: (rows, tactic).
    pub moe_tactics: Vec<(i64, Vec<i64>)>,
    /// The custom all-reduce algorithms passed, in order.
    pub all_reduce_algos: Vec<String>,
    /// The launches recorded so far while capturing (None when not capturing).
    capture: Option<Vec<FakeOp>>,
    /// The captured graphs by key (a decode batch size; S3 and S4 capture key 1 only).
    graphs: BTreeMap<usize, Vec<FakeOp>>,
    /// The key the next capture or replay acts on (0 reads as 1).
    graph_key: usize,
    /// Graph replays run.
    pub replays: usize,
    /// TGV o_proj launches run: rows of each.
    pub tgv_rows: Vec<usize>,
    /// Every distinct launch run (not recorded) while [`FakeDevice::log_calls`] is set, described without
    /// addresses, in first-seen order.
    pub call_log: Vec<Value>,
    call_keys: BTreeSet<String>,
    pub log_calls: bool,
    /// Set while a graph replay runs: the call log marks those launches `"graph": true`.
    replaying: bool,
    /// The stream plan (None: [`ENGINE_STREAMS`]).
    stream_plan: Option<StreamPlan>,
    /// Launches (recorded or run directly, not replayed) per stream they resolved to.
    pub launch_streams: BTreeMap<&'static str, usize>,
    /// The streams the environment allocator's allocations went to, with their counts.
    pub alloc_streams: BTreeMap<&'static str, usize>,
    /// True for an S4 device: the communicator has the symmetric push and pull planes (the 2shot_pull path)
    /// and the sampler is bound.
    pub symmetric: bool,
    /// Allocations made while capturing (the graph's memory, kept by [`Device::release_to`]).
    capture_allocs: BTreeSet<u64>,
    /// Bytes the current capture has allocated, counted as the CUDA device's capture arena counts them
    /// (each allocation at the next 256-byte boundary; reset per capture), and the peak over captures.
    capture_used: usize,
    pub capture_peak: usize,
    /// The capture arena's bytes per graph key.
    pub capture_peak_by_key: BTreeMap<usize, usize>,
    /// Sampler calls run.
    pub samples: usize,
    /// The row sampler's bound size (rows, penalty slots) and its penalty state.
    row_sampler: Option<(usize, u32)>,
    row_penalties: crate::mimo::sampler::HostPenalties,
    /// Test faults of the verify edit check: the verify's edits leave one finite value one bit off; its logprobs
    /// report the first chosen value 0.01 off.
    pub edit_fault: bool,
    pub logprob_fault: bool,
    /// Rows the row sampler took.
    pub rows_sampled: usize,
    /// The step pool ([`Device::use_step_pool`]) and whether its blocks are filled. Its chunks are addresses
    /// alone; a block handed out is an allocation of its own here, so a launch that runs past its block, or
    /// uses one given back, is refused as on any other allocation.
    pool: Option<StepPool>,
    pool_fill: bool,
    /// Whether the torch capture pool is open ([`Device::torch_capture_pool`]), and how many captures opened it.
    torch_pool_open: bool,
    pub torch_pools: usize,
    /// The timing marks made ([`Device::timing_mark`]; the fake measures nothing).
    timing_marks: usize,
}

/// The step pool's first chunk: far below the plain allocations ([`BASE`]).
const POOL_BASE: u64 = 0x7000_0000_0000;

fn kind_of(s: &Seen) -> Kind {
    match s {
        Seen::None => Kind::None,
        Seen::Int(_) => Kind::Int,
        Seen::Float(_) => Kind::Float,
        Seen::Bool(_) => Kind::Bool,
        Seen::Str(_) => Kind::Str,
        Seen::Object(_) => Kind::Object,
        Seen::Tensor(t) => Kind::Tensor(t.dtype.unwrap_or(Dt::Bf16), t.shape.len()),
        Seen::Other(_) => Kind::None,
    }
}

impl FakeDevice {
    pub fn new() -> FakeDevice {
        FakeDevice { next: BASE, next_object: 0x0b1e_c700, ..Default::default() }
    }

    /// Sets the stream plan the fake models (the engine's by default; a control plan for rehearsals).
    pub fn set_stream_plan(&mut self, plan: StreamPlan) {
        self.stream_plan = Some(plan);
    }

    /// The streams of this device under its plan.
    pub fn streams(&self) -> Streams {
        Streams::of(self.stream_plan.unwrap_or(ENGINE_STREAMS))
    }

    /// A fake whose weight allocations ([`Device::alloc_weight`]) keep no host bytes: uploads into them are
    /// bounds-checked and dropped, reads fail. No stand-in reads a weight it was not given as a plain
    /// allocation, so a full-model rehearsal fits in host memory.
    pub fn with_virtual_weights() -> FakeDevice {
        FakeDevice { virtual_weights: true, ..FakeDevice::new() }
    }

    /// The allocation holding `[ptr, ptr + bytes)`: (base, offset, virtual).
    fn find(&self, ptr: u64, bytes: u64) -> Result<(u64, usize, bool)> {
        let real = self.mem.range(..=ptr).next_back().map(|(&b, v)| (b, v.len(), false));
        let virt = self.virt.range(..=ptr).next_back().map(|(&b, &n)| (b, n, true));
        let (base, len, is_virtual) = match (real, virt) {
            (Some(r), Some(v)) => {
                if r.0 >= v.0 {
                    r
                } else {
                    v
                }
            }
            (Some(r), None) => r,
            (None, Some(v)) => v,
            (None, None) => return Err(err(format!("{ptr:#x} is not device memory"))),
        };
        let off = ptr - base;
        if off + bytes > len as u64 {
            return Err(err(format!("{bytes} bytes at {ptr:#x} run past the allocation at {base:#x} ({len} bytes)")));
        }
        Ok((base, off as usize, is_virtual))
    }

    fn locate(&self, ptr: u64, bytes: u64) -> Result<(u64, usize)> {
        let (base, off, _) = self.find(ptr, bytes)?;
        Ok((base, off))
    }

    pub fn read(&self, ptr: u64, bytes: usize) -> Result<Vec<u8>> {
        if self.capture.is_some() {
            return Err(err("a host read inside the graph capture"));
        }
        let (base, off, is_virtual) = self.find(ptr, bytes as u64)?;
        if is_virtual {
            return Err(err(format!("{ptr:#x} is a virtual weight (no host bytes)")));
        }
        Ok(self.mem[&base][off..off + bytes].to_vec())
    }

    pub fn write(&mut self, ptr: u64, data: &[u8]) -> Result<()> {
        let (base, off, is_virtual) = self.find(ptr, data.len() as u64)?;
        if !is_virtual {
            self.mem.get_mut(&base).expect("located")[off..off + data.len()].copy_from_slice(data);
        }
        Ok(())
    }

    fn read_f32(&self, ptr: u64, n: usize) -> Result<Vec<f32>> {
        Ok(self.read(ptr, n * 4)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
    }

    fn new_object(&mut self, o: FakeObject) -> u64 {
        self.next_object += 16;
        self.objects.insert(self.next_object, o);
        self.next_object
    }

    /// Turns the array and owned-tensor arguments into fake objects, as the CUDA device makes TVM-FFI
    /// objects; returns the handles made (released after the call).
    fn make_objects(&mut self, frame: &mut Frame) -> Result<Vec<u64>> {
        let mut made = Vec::new();
        for i in 0..frame.args.len() {
            let (ti, o) = match &frame.args[i] {
                Arg::IntArray(v) => (FAKE_ARRAY_TYPE_INDEX, FakeObject::Ints(v.clone())),
                Arg::EmptyArray => (FAKE_ARRAY_TYPE_INDEX, FakeObject::Ints(Vec::new())),
                Arg::OwnedTensor(t) => {
                    if t.ptr % 16 != 0 || t.strides.last() != Some(&1) {
                        return Err(err("an owned tensor must be 16-byte aligned with a unit innermost stride"));
                    }
                    self.locate(t.ptr, t.extent_bytes())?;
                    (FAKE_TENSOR_TYPE_INDEX, FakeObject::Tensor(t.clone()))
                }
                _ => continue,
            };
            let h = self.new_object(o);
            made.push(h);
            frame.args[i] = Arg::Prebuilt(Any { type_index: ti, pad: 0, value: h });
        }
        Ok(made)
    }

    fn read_u16(&self, ptr: u64, n: usize) -> Result<Vec<u16>> {
        Ok(self.read(ptr, n * 2)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    fn write_u16(&mut self, ptr: u64, v: &[u16]) -> Result<()> {
        self.write(ptr, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    fn read_i64(&self, ptr: u64, n: usize) -> Result<Vec<i64>> {
        Ok(self.read(ptr, n * 8)?.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes"))).collect())
    }

    fn read_i32(&self, ptr: u64, n: usize) -> Result<Vec<i32>> {
        Ok(self.read(ptr, n * 4)?.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
    }

    fn write_f32(&mut self, ptr: u64, v: &[f32]) -> Result<()> {
        self.write(ptr, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    fn write_i32(&mut self, ptr: u64, v: &[i32]) -> Result<()> {
        self.write(ptr, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    /// The torch shim's preconditions: outside a capture, an S4 device, torch's current stream the device's.
    /// [`FakeDevice::shim_check`] for the torch ops a graph may capture: inside a capture only while the torch
    /// capture pool is open.
    fn torch_capture_check(&self, what: &str, rows: usize) -> Result<()> {
        if self.capture.is_some() && !self.torch_pool_open {
            return Err(err(format!("{what} captured outside the torch capture pool")));
        }
        if !self.symmetric {
            return Err(err(format!("{what} needs an S4 device")));
        }
        if rows == 0 {
            return Err(err(format!("{what} on no rows")));
        }
        let st = self.streams();
        if st.torch_current != st.device {
            return Err(err(format!("{what}: torch's current stream ({}) is not the device's ({})", st.torch_current.name(), st.device.name())));
        }
        Ok(())
    }

    fn shim_check(&self, what: &str, rows: usize) -> Result<()> {
        if self.capture.is_some() {
            return Err(err(format!("{what} inside the graph capture")));
        }
        if !self.symmetric {
            return Err(err(format!("{what} needs an S4 device")));
        }
        if rows == 0 {
            return Err(err(format!("{what} on no rows")));
        }
        let st = self.streams();
        if st.torch_current != st.device {
            return Err(err(format!("{what}: torch's current stream ({}) is not the device's ({})", st.torch_current.name(), st.device.name())));
        }
        Ok(())
    }

    /// A `[rows, cols]` view with a row pitch, read row by row.
    fn read_rows_u16(&self, t: &SeenTensor) -> Result<Vec<u16>> {
        let (rows, cols, pitch) = (t.shape[0] as usize, t.shape[1] as usize, t.strides[0] as u64);
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows as u64 {
            out.extend(self.read_u16(t.ptr + r * pitch * 2, cols)?);
        }
        Ok(out)
    }

    fn write_rows_u16(&mut self, t: &SeenTensor, v: &[u16]) -> Result<()> {
        let (rows, cols, pitch) = (t.shape[0] as usize, t.shape[1] as usize, t.strides[0] as u64);
        for r in 0..rows {
            self.write_u16(t.ptr + r as u64 * pitch * 2, &v[r * cols..(r + 1) * cols])?;
        }
        Ok(())
    }

    /// The competitor's argument check, plus the device-memory rules.
    pub fn check(&self, entry: Entry, seen: &[Seen]) -> Result<()> {
        let split = matches!(seen.get(3), Some(Seen::Tensor(t)) if t.dtype == Some(Dt::F32));
        let sig = signature(entry, split);
        if seen.len() != sig.len() {
            return Err(err(format!("{}: {} arguments, the signature takes {}", entry.role(), seen.len(), sig.len())));
        }
        let mut spans = Vec::new();
        for (i, (s, want)) in seen.iter().zip(&sig).enumerate() {
            let got = kind_of(s);
            if got != *want {
                return Err(err(format!("{} argument {i}: {got:?}, the signature takes {want:?}", entry.role())));
            }
            if let Seen::Tensor(t) = s {
                if t.dtype.is_none() || t.device.device_type != DL_CUDA || t.byte_offset != 0 {
                    return Err(err(format!("{} argument {i}: not a plain CUDA tensor", entry.role())));
                }
                // The UE8M0 scale tensors (the act-quant output, both GEMM scale operands) are column major.
                let mn_major = matches!((entry, i), (Entry::ActQuant, 2) | (Entry::Fp8Gemm, 1) | (Entry::Fp8Gemm, 3));
                // The combine reads and writes the LSE through transposed views (the head dimension is not
                // innermost): some dimension has unit stride.
                let transposed_lse = matches!((entry, i), (Entry::Fa4Combine(_), 1) | (Entry::Fa4Combine(_), 3));
                let unit_ok = if transposed_lse {
                    t.strides.contains(&1)
                } else {
                    (if mn_major { t.strides.first() } else { t.strides.last() }) == Some(&1)
                };
                if !unit_ok || t.shape.iter().any(|&n| n < 1) || t.strides.iter().any(|&s| s < 1) {
                    return Err(err(format!(
                        "{} argument {i}: needs positive extents and a unit {} stride",
                        entry.role(),
                        if mn_major { "leading (MN-major)" } else { "innermost" }
                    )));
                }
                let dt = t.dtype.expect("checked");
                let unit = dt.size() as u64;
                if t.ptr % 16 != 0 && !(entry == Entry::ActQuant && i == 2) {
                    return Err(err(format!("{} argument {i}: {:#x} is not 16-byte aligned", entry.role(), t.ptr)));
                }
                let last: i64 = t.shape.iter().zip(&t.strides).map(|(&n, &s)| (n - 1) * s).sum();
                let extent = (last as u64 + 1) * unit;
                self.locate(t.ptr, extent)?;
                spans.push((i, t.ptr, t.ptr + extent));
            }
        }
        let outs = outputs(entry);
        for &(i, a0, a1) in &spans {
            for &(j, b0, b1) in &spans {
                let in_place = matches!((entry, i, j), (Entry::Rope, _, _) | (Entry::FusedAddRmsNorm, _, _) | (Entry::KvStore | Entry::KvStoreSwa, 2 | 3, 2 | 3));
                if i < j && (outs.contains(&i) || outs.contains(&j)) && a0 < b1 && b0 < a1 && !in_place {
                    return Err(err(format!("{} arguments {i} and {j} overlap", entry.role())));
                }
            }
        }
        Ok(())
    }

    fn run(&mut self, entry: Entry, s: &[Seen], anys: &[Any]) -> Result<()> {
        let t = |i: usize| match &s[i] {
            Seen::Tensor(t) => t.clone(),
            _ => unreachable!("checked"),
        };
        let int = |i: usize| match s[i] {
            Seen::Int(v) => v,
            _ => unreachable!("checked"),
        };
        match entry {
            Entry::RmsNorm | Entry::FusedAddRmsNorm => {
                let (x, w) = (t(0), t(if entry == Entry::RmsNorm { 1 } else { 2 }));
                let (rows, cols) = (x.shape[0] as usize, x.shape[1] as usize);
                if int(3) as usize != rows || w.shape[0] as usize != cols {
                    return Err(err("norm: M or the weight width disagrees with x"));
                }
                let weight = self.read_u16(w.ptr, cols)?;
                let mut xv = self.read_rows_u16(&x)?;
                if entry == Entry::FusedAddRmsNorm {
                    let r = t(1);
                    let rv = self.read_rows_u16(&r)?;
                    let sum: Vec<u16> = xv.iter().zip(&rv).map(|(&a, &b)| f32_to_bf16(bf16_to_f32(a) + bf16_to_f32(b))).collect();
                    self.write_rows_u16(&r, &sum)?;
                    xv = host_rmsnorm(&sum, cols, &weight);
                    self.write_rows_u16(&x, &xv)
                } else {
                    let y = host_rmsnorm(&xv, cols, &weight);
                    self.write_rows_u16(&t(2), &y)
                }
            }
            Entry::ActQuant => {
                let (x, q, sc) = (t(0), t(1), t(2));
                if q.shape != x.shape || sc.shape != vec![x.shape[0], x.shape[1] / 512] || sc.strides[0] != 1 {
                    return Err(err("act_quant: output shapes or the MN-major scale layout disagree"));
                }
                let xv = self.read_rows_u16(&x)?;
                let bytes: Vec<u8> = xv.iter().map(|v| (v >> 8) as u8).collect();
                self.write(q.ptr, &bytes)?;
                let (m, words, pitch) = (sc.shape[0] as u64, sc.shape[1] as u64, sc.strides[1] as u64);
                for w in 0..words {
                    self.write(sc.ptr + w * pitch * 4, &vec![0x7f; m as usize * 4])?;
                }
                Ok(())
            }
            Entry::Fp8Gemm => {
                let (a, b, d) = (t(0), t(2), t(4));
                let (m, k, n) = (a.shape[0] as usize, a.shape[1] as usize, b.shape[0] as usize);
                if b.shape[1] as usize != k || d.shape != vec![m as i64, n as i64] || t(3).strides != vec![1, n as i64] {
                    return Err(err("fp8_gemm: a, b, d or the weight scale layout disagree"));
                }
                let av = self.read(a.ptr, m * k)?;
                let out: Vec<u16> = (0..m).flat_map(|r| (0..n).map(move |c| (r, c))).map(|(r, c)| (av[r * k + c % k] as u16) << 8).collect();
                self.write_u16(d.ptr, &out)
            }
            Entry::Rope => {
                let (pos, q, k, table) = (t(0), t(1), t(2), t(4));
                let n = pos.shape[0] as usize;
                if q.shape[0] as usize != n || k.shape[0] as usize != n || int(3) != QK_DIM as i64 || table.shape[1] != ROPE_DIM as i64 {
                    return Err(err("rope: token counts, head size or table width disagree"));
                }
                let positions = self.read_i64(pos.ptr, n)?;
                if positions.iter().any(|&p| p < 0 || p >= table.shape[0]) {
                    return Err(err("rope: a position is outside the cos/sin table"));
                }
                Ok(())
            }
            Entry::RopeScaleStore => {
                // The competitor's checks (`BF16RopeScaleStoreKernel::run`), then the stand-in: q copied as is
                // (RoPE is not modelled, as for `rotary_embedding`), k stored as is, v stored times the scale;
                // location 0 (the graph's padded rows) stores nothing, as the kernel.
                let (qkv, q, kc, vc, table, pos, loc) = (t(0), t(1), t(2), t(3), t(4), t(5), t(6));
                let n = qkv.shape[0] as usize;
                let (heads, d, dv) = (kc.shape[1] as usize, kc.shape[2] as usize, vc.shape[2] as usize);
                let qw = q.shape[1] as usize;
                if q.shape[0] as usize != n || pos.shape[0] as usize != n || loc.shape[0] as usize != n {
                    return Err(err("rope_scale_store: token counts disagree"));
                }
                if vc.shape[0] != kc.shape[0] || vc.shape[1] != kc.shape[1] || qw % d != 0 || qkv.shape[1] as usize != qw + heads * (d + dv) {
                    return Err(err("rope_scale_store: invalid fused QKV width or cache shapes"));
                }
                if table.shape[1] != ROPE_DIM as i64 || ROPE_DIM > d {
                    return Err(err("rope_scale_store: invalid rotary dimension"));
                }
                let scale = match s[7] {
                    Seen::Float(v) => v as f32,
                    _ => unreachable!("checked"),
                };
                let positions = self.read_i64(pos.ptr, n)?;
                if positions.iter().any(|&p| p < 0 || p >= table.shape[0]) {
                    return Err(err("rope_scale_store: a position is outside the cos/sin table"));
                }
                let slots = self.read_i64(loc.ptr, n)?;
                let rows = self.read_rows_u16(&qkv)?;
                let width = qkv.shape[1] as usize;
                let (kw, vw) = (heads * d, heads * dv);
                for (i, &slot) in slots.iter().enumerate() {
                    if slot < 0 || slot >= kc.shape[0] {
                        return Err(err("rope_scale_store: a location is outside the cache"));
                    }
                    let row = &rows[i * width..(i + 1) * width];
                    self.write_u16(q.ptr + (i * qw * 2) as u64, &row[..qw])?;
                    if slot == 0 {
                        continue;
                    }
                    self.write_u16(kc.ptr + slot as u64 * kw as u64 * 2, &row[qw..qw + kw])?;
                    let v: Vec<u16> = row[qw + kw..].iter().map(|&x| f32_to_bf16(bf16_to_f32(x) * scale)).collect();
                    self.write_u16(vc.ptr + slot as u64 * vw as u64 * 2, &v)?;
                }
                Ok(())
            }
            Entry::VerifyTreeGreedy | Entry::TreeSampling => {
                // The competitor's shape checks (`speculative/tree.cuh`, `speculative/sampling.cuh`), then the
                // walk of `VerifyTreeGreedy` / `TreeSpeculativeSamplingTargetOnly` per request on the host; the
                // final draw of the sampled walk is a sequential scan (the device's block scan sums in another
                // order, so its last bits may pick a neighbouring token at a bucket edge).
                let sampled = entry == Entry::TreeSampling;
                let (pred, acc, num, cand, idx, next, sib) = (t(0), t(1), t(2), t(3), t(4), t(5), t(6));
                let (b, d) = (cand.shape[0] as usize, cand.shape[1] as usize);
                let spec = acc.shape[1] as usize;
                let same = |x: &SeenTensor| x.shape == cand.shape;
                if !same(&idx) || !same(&next) || !same(&sib) || acc.shape[0] as usize != b || num.shape[0] as usize != b || pred.shape[0] as usize != b * d || d == 0 || spec == 0 {
                    return Err(err(format!("{}: shapes disagree", entry.role())));
                }
                let candidates = self.read_i64(cand.ptr, b * d)?;
                let index = self.read_i64(idx.ptr, b * d)?;
                let next_token = self.read_i64(next.ptr, b * d)?;
                let sibling = self.read_i64(sib.ptr, b * d)?;
                let mut predicts = self.read_i32(pred.ptr, b * d)?;
                let mut accept = self.read_i32(acc.ptr, b * spec)?;
                let mut count = vec![0i32; b];
                if !sampled {
                    let target = t(7);
                    if target.shape != cand.shape {
                        return Err(err("speculative_tree: target_predict shape"));
                    }
                    let target = self.read_i64(target.ptr, b * d)?;
                    for bx in 0..b {
                        let mut last = index[bx * d];
                        accept[bx * spec] = last as i32;
                        let (mut n, mut cur) = (0usize, 0i64);
                        for _ in 1..spec {
                            cur = next_token[bx * d + cur as usize];
                            while cur != -1 {
                                let at = bx * d + cur as usize;
                                if candidates[at] == target[last as usize] {
                                    predicts[last as usize] = target[last as usize] as i32;
                                    n += 1;
                                    accept[bx * spec + n] = index[at] as i32;
                                    last = index[at];
                                    break;
                                }
                                cur = sibling[at];
                            }
                            if cur == -1 {
                                break;
                            }
                        }
                        count[bx] = n as i32;
                        predicts[last as usize] = target[last as usize] as i32;
                    }
                } else {
                    let (coins, last_coins, tp, dp) = (t(7), t(8), t(9), t(10));
                    let v = tp.shape[2] as usize;
                    if coins.shape != cand.shape || last_coins.shape[0] as usize != b || tp.shape[0] as usize != b || tp.shape[1] as usize != d || dp.shape != tp.shape || v == 0 || v % 4 != 0 {
                        return Err(err("speculative_sampling: shapes disagree (or the vocabulary is not a multiple of 4)"));
                    }
                    let f = |i: usize| match s[i] {
                        Seen::Float(x) => x as f32,
                        _ => unreachable!("checked"),
                    };
                    let (single, thr_acc) = (f(11), f(12));
                    if !(0.0..=1.0).contains(&single) || !(0.0..=1.0).contains(&thr_acc) {
                        return Err(err("speculative_sampling: a threshold outside [0, 1]"));
                    }
                    let coin_rows = self.read_f32(coins.ptr, b * d)?;
                    let last_coin = self.read_f32(last_coins.ptr, b)?;
                    let target = self.read_f32(tp.ptr, b * d * v)?;
                    let mut draft = self.read_f32(dp.ptr, b * d * v)?;
                    for bx in 0..b {
                        let mut acc_p = 0f32;
                        let mut offset = bx * d * v;
                        let mut coin = coin_rows[bx * d];
                        let mut last = index[bx * d];
                        accept[bx * spec] = last as i32;
                        let (mut n, mut cur) = (0usize, 0i64);
                        for _ in 1..spec {
                            cur = next_token[bx * d + cur as usize];
                            while cur != -1 {
                                let at = bx * d + cur as usize;
                                let tok = candidates[at] as usize;
                                let single_p = target[offset + tok];
                                acc_p += single_p;
                                if single_p > 0.0 && (coin < acc_p / thr_acc || single_p >= single) {
                                    acc_p = 0.0;
                                    offset = at * v;
                                    coin = coin_rows[at];
                                    predicts[last as usize] = tok as i32;
                                    n += 1;
                                    accept[bx * spec + n] = index[at] as i32;
                                    last = index[at];
                                    break;
                                }
                                draft[offset + tok] = target[offset + tok];
                                cur = sibling[at];
                            }
                            if cur == -1 {
                                break;
                            }
                        }
                        count[bx] = n as i32;
                        let bonus = n == spec - 1;
                        let relu = |i: usize| (target[offset + i] - if bonus { 0.0 } else { draft[offset + i] }).max(0.0);
                        let sum: f32 = (0..v).map(relu).sum();
                        let u = last_coin[bx] * sum;
                        let (mut run, mut pick, mut last_valid) = (0f32, None, None);
                        for i in 0..v {
                            let x = relu(i);
                            if x > 0.0 {
                                last_valid = Some(i);
                            }
                            run += x;
                            if run > u && x > 0.0 {
                                pick = Some(i);
                                break;
                            }
                        }
                        predicts[last as usize] = pick.or(last_valid).unwrap_or(v - 1) as i32;
                    }
                    self.write_f32(dp.ptr, &draft)?;
                }
                self.write_i32(pred.ptr, &predicts)?;
                self.write_i32(acc.ptr, &accept)?;
                self.write_i32(num.ptr, &count)?;
                Ok(())
            }
            Entry::KvStore | Entry::KvStoreSwa => {
                let (k, v, kc, vc, idx) = (t(0), t(1), t(2), t(3), t(4));
                let width = if entry == Entry::KvStore { 4 * QK_DIM } else { 8 * QK_DIM };
                if k.shape[1] as usize != width {
                    return Err(err(format!("{}: the key rows are not {width} wide", entry.role())));
                }
                let n = k.shape[0] as usize;
                let (kw, vw) = (k.shape[1] as usize, v.shape[1] as usize);
                if kc.shape[1] as usize != kw || vc.shape[1] as usize != vw || int(5) != kc.shape[0] {
                    return Err(err("kv_store: row widths or size_limit disagree with the caches"));
                }
                let slots = self.read_i64(idx.ptr, n)?;
                let (kv, vv) = (self.read_rows_u16(&k)?, self.read_rows_u16(&v)?);
                for (i, &slot) in slots.iter().enumerate() {
                    if slot < 0 || slot >= int(5) {
                        return Err(err("kv_store: a slot is outside the cache"));
                    }
                    if slot == int(6) {
                        continue;
                    }
                    self.write_u16(kc.ptr + slot as u64 * kw as u64 * 2, &kv[i * kw..(i + 1) * kw])?;
                    self.write_u16(vc.ptr + slot as u64 * vw as u64 * 2, &vv[i * vw..(i + 1) * vw])?;
                }
                Ok(())
            }
            Entry::SiluAndMul => {
                let (x, o) = (t(0), t(1));
                if s[2] != Seen::Str("silu".into()) || o.shape != vec![x.shape[0], x.shape[1] / 2] {
                    return Err(err("silu_and_mul: op name or output shape"));
                }
                let xv = self.read_rows_u16(&x)?;
                let (cols, half) = (x.shape[1] as usize, x.shape[1] as usize / 2);
                let out: Vec<u16> = xv
                    .chunks_exact(cols)
                    .flat_map(|row| {
                        (0..half).map(move |c| {
                            let g = bf16_to_f32(row[c]);
                            f32_to_bf16(g / (1.0 + (-g).exp()) * bf16_to_f32(row[half + c]))
                        })
                    })
                    .collect();
                self.write_u16(o.ptr, &out)
            }
            Entry::Fa4Fwd(key) => {
                let (q, kc, o, lse, cu, used, table) = (t(0), t(1), t(3), t(4), t(6), t(9), t(10));
                let rows = q.shape[0];
                let split = o.shape.len() == 4;
                if split != key.split() {
                    return Err(err("fa4: the output rank does not match the object's split mode"));
                }
                let batch = used.shape[0] as usize;
                if cu.shape != vec![batch as i64 + 1] || table.shape[0] as usize != batch {
                    return Err(err("fa4: cu_seqlens_q, seqused_k and the page table disagree on the batch"));
                }
                let cuv = self.read_i32(cu.ptr, batch + 1)?;
                let used_k = self.read_i32(used.ptr, batch)?;
                let width = table.shape[1] as usize;
                let pages = self.read_i32(table.ptr, batch * width)?;
                let q_lens: Vec<i32> = cuv.windows(2).map(|w| w[1] - w[0]).collect();
                // Fewer keys than query rows is a padded draft-extend request of the competitor's (`seq_lens` 1,
                // 4 rows): causal from the bottom right, its first rows read no key and the kernel writes zeros.
                if cuv[0] != 0
                    || cuv[batch] != rows as i32
                    || q_lens.iter().any(|&q| q < 1)
                    || used_k.iter().any(|&k| k < 1 || k as usize > width * 128)
                {
                    return Err(err("fa4: cu_seqlens_q, seqused_k or the page table width disagree"));
                }
                if pages.iter().any(|&p| p < 0 || p as i64 >= kc.shape[0]) {
                    return Err(err("fa4: a page index is outside the pool"));
                }
                if !matches!(s[5], Seen::Float(x) if x > 0.0) {
                    return Err(err("fa4: softmax_scale"));
                }
                // Stand-in: each output row is the first 128 dims of the query row.
                let h = q.shape[1] as usize;
                let qv = self.read_u16(q.ptr, rows as usize * h * QK_DIM)?;
                let mut first: Vec<u16> = qv.chunks_exact(QK_DIM).flat_map(|r| r[..128].to_vec()).collect();
                for b in 0..batch {
                    let (q, k) = (q_lens[b], used_k[b]);
                    for j in 0..(q - k).max(0) {
                        let r = (cuv[b] + j) as usize;
                        first[r * h * 128..(r + 1) * h * 128].fill(0);
                    }
                }
                if split {
                    let s_n = o.shape[0] as usize;
                    let f: Vec<u8> = first.iter().flat_map(|&v| bf16_to_f32(v).to_le_bytes()).collect();
                    for i in 0..s_n {
                        self.write(o.ptr + (i * f.len()) as u64, &f)?;
                    }
                    self.write(lse.ptr, &vec![0u8; s_n * h * rows as usize * 4])
                } else {
                    self.write_u16(o.ptr, &first)?;
                    self.write(lse.ptr, &vec![0u8; h * rows as usize * 4])
                }
            }
            Entry::Mxfp8Quant(v) => {
                let (x, q, sf) = (t(0), t(1), t(2));
                let (m, k) = (x.shape[0] as usize, x.shape[1] as usize);
                let total = m * k / 32;
                let blocks = total.div_ceil(v.sf_blocks_per_tb()).min(148 * 4);
                if q.shape != x.shape || sf.shape != vec![total as i64] || int(3) != total as i64 || int(4) != blocks as i64 {
                    return Err(err("mxfp8: output shapes, total_sf_blocks or num_blocks disagree"));
                }
                if v != super::Mxfp8Variant::for_rows(m) {
                    return Err(err("mxfp8: the kernel variant does not match the row count"));
                }
                let xv = self.read_rows_u16(&x)?;
                let (mut qb, mut sb) = (Vec::with_capacity(m * k), Vec::with_capacity(total));
                for row in xv.chunks_exact(k) {
                    let (a, b) = quantize_row(row);
                    qb.extend(a);
                    sb.extend(b);
                }
                self.write(q.ptr, &qb)?;
                self.write(sf.ptr, &sb)
            }
            Entry::FusedMoe => {
                let (ids, weights, hidden, out) = (t(2), t(3), t(5), t(34));
                let m = hidden.shape[0];
                let ints = |i: usize| match s[i] {
                    Seen::Int(v) => v,
                    _ => unreachable!("checked"),
                };
                // The launcher's switch knows input modes 0..=2 only; any other value silently reads the
                // ids as packed (score, idx) pairs and the weights as bf16.
                if int(0) != ROUTING_UNPACKED_PRECOMPUTED
                    || int(30) != ROUTING_METHOD_TOPK
                    || int(33) != ACTIVATION_SWIGLU
                    || ints(21) != ROUTED_EXPERTS as i64
                    || ints(22) != TOP_K as i64
                    || ints(28) != LOCAL_EXPERTS as i64
                {
                    return Err(err("fused_moe: routing input mode, routing method, activation, expert counts or top-k"));
                }
                if ids.shape != vec![m, TOP_K as i64] || weights.shape != ids.shape || out.shape != vec![m, HIDDEN as i64] {
                    return Err(err("fused_moe: ids, weights or output shapes"));
                }
                let tactic = match self.objects.get(&anys[35].value) {
                    Some(FakeObject::Ints(v)) if v.len() == 2 => v.clone(),
                    _ => return Err(err("fused_moe: the tactic is not a two-integer array")),
                };
                self.moe_tactics.push((m, tactic));
                // Stand-in: each row is the dequantized activation times the sum of the routing weights of the
                // experts local to this rank (so the EP combine adds the rows back to the routed sum).
                let lo = ints(27);
                let idv = self.read_i32(ids.ptr, (m * 8) as usize)?;
                let wv = self.read_f32(weights.ptr, (m * 8) as usize)?;
                let hv = self.read(hidden.ptr, (m as usize) * HIDDEN)?;
                let mut o = Vec::with_capacity(m as usize * HIDDEN);
                for r in 0..m as usize {
                    let w: f32 = (0..8)
                        .filter(|&j| (lo..lo + LOCAL_EXPERTS as i64).contains(&(idv[r * 8 + j] as i64)))
                        .map(|j| wv[r * 8 + j])
                        .sum();
                    o.extend(hv[r * HIDDEN..(r + 1) * HIDDEN].iter().map(|&b| f32_to_bf16(e4m3_to_f32(b) * w)));
                }
                self.write_u16(out.ptr, &o)
            }
            Entry::RegisterCommunicator => Ok(()),
            Entry::AllReduce => {
                if !matches!(self.objects.get(&anys[0].value), Some(FakeObject::Communicator)) {
                    return Err(err("all_reduce: the first argument is not the communicator"));
                }
                if !matches!(self.objects.get(&anys[1].value), Some(FakeObject::Tensor(t)) if t.dtype == Dt::Bf16) {
                    return Err(err("all_reduce: the input is not a bf16 tensor object"));
                }
                match &s[2] {
                    Seen::Str(a) => self.all_reduce_algos.push(a.clone()),
                    _ => unreachable!("checked"),
                }
                Ok(())
            }
            Entry::FiTopKRenorm | Entry::FiTopPRenorm => {
                // The checks of FlashInfer's `top_k_renorm_probs` / `top_p_renorm_probs` (`csrc/renorm.cu`,
                // `check_tensor_param`), the buffer sizes `flashinfer/sampling.py` passes for the call's
                // `is_deterministic` and the competitor's verify call (a per-row array, scalar 0); then the
                // host reference of the device's own renormalizations (the fake models no kernel's bits).
                let (probs, out, param, buf) = (t(0), t(1), t(2), t(5));
                let (rows, vocab) = (probs.shape[0] as usize, probs.shape[1] as usize);
                let top_k = entry == Entry::FiTopKRenorm;
                let det = matches!(s[4], Seen::Bool(true));
                let want = if top_k { FI_ROW_STATES_BYTES } else { fi_top_p_workspace_bytes(rows, vocab, det) };
                if out.shape != probs.shape || param.shape[0] as usize != rows || buf.shape[0] as usize != want {
                    return Err(err(format!("{}: shapes disagree", entry.role())));
                }
                let scalar_zero = if top_k { int(3) == 0 } else { matches!(s[3], Seen::Float(v) if v.to_bits() == 0) };
                if !scalar_zero || !matches!(s[4], Seen::Bool(_)) {
                    return Err(err(format!("{}: not the competitor's verify call", entry.role())));
                }
                if top_k {
                    if self.read(buf.ptr, want)?.iter().any(|&x| x != 0) {
                        return Err(err("flashinfer_sampling: the top-k row states are not zeroed"));
                    }
                    Device::top_k_renorm(self, probs.ptr, rows, vocab, param.ptr, out.ptr)
                } else {
                    Device::top_p_renorm(self, probs.ptr, rows, vocab, param.ptr, out.ptr)
                }
            }
            Entry::Fa4Combine(_) => {
                let (part, out, lse) = (t(0), t(2), t(3));
                let n = (part.shape[1] * part.shape[2] * part.shape[3]) as usize;
                if out.shape != part.shape[1..].to_vec() || lse.shape != vec![part.shape[1], part.shape[2]] {
                    return Err(err("fa4 combine: shapes disagree"));
                }
                let first: Vec<u16> = self.read(part.ptr, n * 4)?.chunks_exact(4).map(|c| f32_to_bf16(f32::from_le_bytes(c.try_into().expect("4")))).collect();
                self.write_u16(out.ptr, &first)
            }
        }
    }
}

impl FakeDevice {
    /// Frees the plain allocations made since `mark` (the step pool's blocks handed out since, with one on)
    /// except `keep` and the captures'. Plain addresses are not reused, so a pointer into freed memory fails on
    /// its next use; a pool's are, so there it fails until the block is handed out again.
    fn free_since(&mut self, mark: u64, keep: &[u64]) {
        let gone: Vec<u64> = match self.pool.as_mut() {
            Some(p) => p.release(mark, keep).into_iter().map(|(p, _)| p).collect(),
            None => self.mem.range(mark..).map(|(&p, _)| p).filter(|p| !self.capture_allocs.contains(p) && !keep.contains(p)).collect(),
        };
        for p in gone {
            self.mem.remove(&p);
        }
    }

    /// A block of the step pool, refused when any byte of it is already someone's.
    fn pool_alloc(&mut self, bytes: usize) -> Result<DevPtr> {
        let pool = self.pool.as_mut().ok_or_else(|| err("no step pool"))?;
        let held = pool.bytes() as u64;
        // A later chunk starts a page past the last, so that the two do not touch.
        let chunks = pool.report()["chunks"].as_u64().unwrap_or(0);
        let p = pool.take_or_grow(bytes, |_| Ok(POOL_BASE + held + chunks * (2 << 20)))?;
        let end = p + bytes.max(1) as u64;
        if let Some((q, n)) = self.mem.range(..end).next_back().map(|(&q, v)| (q, v.len() as u64)) {
            if q + n > p {
                return Err(err(format!("the step pool handed out {p:#x} ({bytes} bytes) inside {q:#x} ({n} bytes)")));
            }
        }
        self.mem.insert(p, vec![if self.pool_fill { 0xff } else { 0xa5 }; bytes.max(1)]);
        Ok(p)
    }
}

impl Device for FakeDevice {
    fn name(&self) -> &'static str {
        "fake"
    }

    fn alloc(&mut self, bytes: usize) -> Result<DevPtr> {
        if self.capture.is_none() && self.pool.is_some() {
            return self.pool_alloc(bytes);
        }
        let p = self.next;
        if self.capture.is_some() {
            self.capture_allocs.insert(p);
            self.capture_used = self.capture_used.div_ceil(256) * 256 + bytes.max(1);
            self.capture_peak = self.capture_peak.max(self.capture_used);
            let used = self.capture_used;
            let peak = self.capture_peak_by_key.entry(self.graph_key.max(1)).or_default();
            *peak = (*peak).max(used);
        }
        self.mem.insert(p, vec![0xa5; bytes.max(1)]);
        self.next += (bytes.max(1) as u64).div_ceil(256) * 256 + 256;
        Ok(p)
    }

    fn upload(&mut self, dst: DevPtr, data: &[u8]) -> Result<()> {
        if self.capture.is_some() {
            return Err(err("an upload inside the graph capture"));
        }
        self.write(dst, data)
    }

    fn download(&mut self, src: DevPtr, out: &mut [u8]) -> Result<()> {
        out.copy_from_slice(&self.read(src, out.len())?);
        Ok(())
    }

    fn copy_2d(&mut self, dst: DevPtr, dst_pitch: usize, src: DevPtr, src_pitch: usize, width: usize, rows: usize) -> Result<()> {
        if dst_pitch < width || src_pitch < width {
            return Err(err("copy_2d: a pitch is narrower than the row"));
        }
        if self.record(FakeOp::Copy2d { dst, dst_pitch, src, src_pitch, width, rows })? {
            return Ok(());
        }
        for r in 0..rows as u64 {
            let row = self.read(src + r * src_pitch as u64, width)?;
            self.write(dst + r * dst_pitch as u64, &row)?;
        }
        Ok(())
    }

    fn call(&mut self, entry: Entry, frame: &mut Frame) -> Result<()> {
        if self.record(FakeOp::Call(entry, frame.args.clone()))? {
            return Ok(());
        }
        let mut entry_log = json!({"call": entry.role(), "entry": format!("{entry:?}"), "args": describe_call(&frame.args)});
        // The attention calls carry their query lengths (cu_seqlens_q's values), which the argument check
        // needs for the longest query of a call over more than one request.
        let cu_at = match entry {
            Entry::Fa4Fwd(_) => Some(6),
            Entry::Fa4Combine(_) => Some(4),
            _ => None,
        };
        if let Some(Arg::Tensor(t)) = cu_at.and_then(|i| frame.args.get(i)) {
            if let Ok(v) = self.read_i32(t.ptr, t.shape.iter().product::<i64>().max(0) as usize) {
                entry_log["cu_seqlens_q"] = json!(v);
            }
        }
        self.log(entry_log);
        let made = self.make_objects(frame)?;
        let r = self.call_made(entry, frame);
        for h in made {
            self.objects.remove(&h);
        }
        r
    }

    fn alloc_pool(&mut self, bytes: usize) -> Result<DevPtr> {
        if bytes <= FAKE_POOL_HOST_BYTES {
            self.alloc(bytes)
        } else {
            self.alloc_weight(bytes)
        }
    }

    fn alloc_weight(&mut self, bytes: usize) -> Result<DevPtr> {
        if !self.virtual_weights {
            return self.alloc(bytes);
        }
        let p = self.next;
        self.virt.insert(p, bytes.max(1));
        self.next += (bytes.max(1) as u64).div_ceil(256) * 256 + 256;
        Ok(p)
    }

    fn memset_zero(&mut self, dst: DevPtr, bytes: usize) -> Result<()> {
        if self.record(FakeOp::Memset { dst, bytes })? {
            return Ok(());
        }
        self.write(dst, &vec![0u8; bytes])
    }

    fn router_topk(&mut self, r: &RouterLaunch) -> Result<()> {
        if self.record(FakeOp::Router(*r))? {
            return Ok(());
        }
        self.log(json!({"call": "router", "m": r.m, "launch": super::cuda_s2::router_launch_desc(r.m)}));
        if r.m == 0 {
            return Ok(());
        }
        let n = ROUTED_EXPERTS;
        let scores = self.read_f32(r.scores, r.m * n)?;
        let bias = self.read_f32(r.bias, n)?;
        self.locate(r.packed, 4)?;
        let (mut ids, mut weights) = (Vec::with_capacity(r.m * TOP_K), Vec::with_capacity(r.m * TOP_K));
        for row in scores.chunks_exact(n) {
            let sig: Vec<f32> = row.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| (sig[b] + bias[b]).total_cmp(&(sig[a] + bias[a])).then(a.cmp(&b)));
            let top = &order[..TOP_K];
            let sum: f32 = top.iter().map(|&e| sig[e]).sum();
            ids.extend(top.iter().map(|&e| e as i32));
            weights.extend(top.iter().map(|&e| sig[e] / sum));
        }
        self.write(r.ids, &ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        self.write(r.weights, &weights.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    fn v_scale(&mut self, src: DevPtr, src_stride: usize, dst: DevPtr, rows: usize, cols: usize) -> Result<()> {
        if src_stride < cols || !src.is_multiple_of(2) || !dst.is_multiple_of(16) {
            return Err(err("v_scale: stride or alignment"));
        }
        if self.record(FakeOp::VScale { src, src_stride, dst, rows, cols })? {
            return Ok(());
        }
        self.log(json!({"call": "v_scale", "rows": rows, "cols": cols, "src_stride": src_stride, "factor": crate::mimo::layer0::V_SCALE}));
        for r in 0..rows {
            let v = self.read_u16(src + (r * src_stride * 2) as u64, cols)?;
            let o: Vec<u16> = v.iter().map(|&x| v_scale_host(x)).collect();
            self.write_u16(dst + (r * cols * 2) as u64, &o)?;
        }
        Ok(())
    }

    fn gemm_bf16(&mut self, g: &BlasGemm) -> Result<BlasReport> {
        let (m, n, k) = (g.m as usize, g.n as usize, g.k as usize);
        if g.lda < g.k || g.ldb < g.k || g.ldc < g.m || m == 0 || n == 0 || k == 0 {
            return Err(err("gemm: leading dimensions"));
        }
        if self.record(FakeOp::Gemm(*g))? {
            return Ok(BlasReport::default());
        }
        self.log(json!({"call": "cublas", "path": g.path.name(), "args": super::cuda::blas_call_desc(g)}));
        let out_bytes = g.out.bytes();
        for (p, rows, ld, cols, unit) in [(g.a, m, g.lda, k, 2), (g.b, n, g.ldb, k, 2), (g.c, n, g.ldc, m, out_bytes)] {
            if torch_alignment(p) < 16 {
                return Err(err("gemm: a matrix is not 16-byte aligned"));
            }
            self.locate(p, (((rows - 1) * ld as usize) + cols) as u64 * unit as u64)?;
        }
        self.gemms.push(*g);
        // Stand-in: C row r (an x row) column c takes x[r, c mod k] (widened to fp32 for an fp32 output).
        let b = self.read_u16(g.b, (n - 1) * g.ldb as usize + k)?;
        let ldc = g.ldc as usize;
        for r in 0..n {
            let row: Vec<u16> = (0..m).map(|c| b[r * g.ldb as usize + c % k]).collect();
            let at = g.c + (r * ldc * out_bytes) as u64;
            match g.out {
                BlasOut::Bf16 => self.write_u16(at, &row)?,
                BlasOut::F32 => self.write(at, &row.iter().flat_map(|&x| bf16_to_f32(x).to_le_bytes()).collect::<Vec<u8>>())?,
            }
        }
        Ok(BlasReport::default())
    }

    fn sync(&mut self) -> Result<()> {
        if self.capture.is_some() {
            return Err(err("a host sync inside the graph capture"));
        }
        Ok(())
    }

    fn tgv_oproj(&mut self, a: DevPtr, w: DevPtr, c: DevPtr, m: usize) -> Result<()> {
        if !(1..=16).contains(&m) {
            return Err(err(format!("tgv: 1..=16 rows, not {m}")));
        }
        let (k, n) = (crate::mimo::layer0::Q_HEADS * crate::mimo::layer0::V_DIM, HIDDEN);
        for p in [a, w, c] {
            if p % 32 != 0 {
                return Err(err("tgv: an operand is not 32-byte aligned (from_dlpack's assumed_align)"));
            }
        }
        self.locate(a, (m * k * 2) as u64)?;
        self.locate(w, (n * k * 2) as u64)?;
        self.locate(c, (m * n * 2) as u64)?;
        if self.record(FakeOp::Tgv { a, w, c, m })? {
            return Ok(());
        }
        let views: Vec<Value> = super::cuda_s3::tgv_tensors(a, w, c, m)
            .iter()
            .map(|t| json!({"shapes": t.dynamic_shapes, "strides": t.dynamic_strides}))
            .collect();
        self.log(json!({"call": "tgv", "m": m, "tensors": views}));
        self.tgv_rows.push(m);
        // Stand-in: output row r column j takes x[r, j] (the o_proj GEMM's cuBLAS stand-in).
        let x = self.read_u16(a, m * k)?;
        let rows: Vec<u16> = (0..m).flat_map(|r| (0..n).map(move |j| (r, j))).map(|(r, j)| x[r * k + j % k]).collect();
        self.write_u16(c, &rows)
    }

    fn begin_capture(&mut self) -> Result<()> {
        let key = self.graph_key.max(1);
        if self.capture.is_some() || self.graphs.contains_key(&key) {
            return Err(err(format!("this device already holds its graph of key {key}")));
        }
        if self.streams().device == super::streams::StreamKind::Legacy {
            return Err(err("the legacy default stream cannot be captured"));
        }
        self.capture = Some(Vec::new());
        self.capture_used = 0;
        Ok(())
    }

    fn end_capture(&mut self) -> Result<()> {
        if self.torch_pool_open {
            return Err(err("end_capture with the torch capture pool open"));
        }
        let ops = self.capture.take().ok_or_else(|| err("end_capture without begin_capture"))?;
        if ops.is_empty() {
            return Err(err("an empty graph"));
        }
        if let Some(v) = capture_stream_violation(self.streams().device) {
            return Err(err(v));
        }
        self.graphs.insert(self.graph_key.max(1), ops);
        Ok(())
    }

    fn select_graph(&mut self, key: usize) -> Result<()> {
        if self.capture.is_some() {
            return Err(err("select a graph while capturing"));
        }
        if key == 0 {
            return Err(err("graph key 0"));
        }
        self.graph_key = key;
        Ok(())
    }

    fn call_log(&self) -> Option<&[Value]> {
        self.log_calls.then_some(self.call_log.as_slice())
    }

    fn streams_report(&self) -> Value {
        let st = self.streams();
        json!({"plan": st.plan.to_json(), "device": st.device.name(), "nonblocking": !st.device.blocking(),
               "tvm_ffi_env_is_device": st.tvm_ffi_env == st.device, "torch_current_is_device": st.torch_current == st.device,
               "allocator_is_device": st.allocator == st.device})
    }

    fn graph_report(&self) -> Value {
        let per_key: BTreeMap<String, usize> = self.graphs.iter().map(|(k, g)| (k.to_string(), g.len())).collect();
        json!({"device": "fake", "graph_launches": self.graph_len(), "graph_keys": per_key, "replays": self.replays, "tgv_launches": self.tgv_rows.len(),
               "capture_arena_peak_bytes": self.capture_peak,
               "capture_arena_peak_by_key": self.capture_peak_by_key.iter().map(|(k, v)| (k.to_string(), *v)).collect::<BTreeMap<_, _>>(),
               "launch_streams": self.launch_streams, "alloc_streams": self.alloc_streams, "symmetric": self.symmetric,
               "samples": self.samples, "live_allocations": self.mem.len()})
    }

    fn alloc_mark(&self) -> u64 {
        self.pool.as_ref().map_or(self.next, StepPool::mark)
    }

    fn release_to(&mut self, mark: u64) -> Result<()> {
        if self.capture.is_some() {
            return Err(err("release inside the graph capture"));
        }
        self.free_since(mark, &[]);
        Ok(())
    }

    fn recycle(&mut self, mark: u64, keep: &[DevPtr]) -> Result<()> {
        if self.capture.is_none() {
            self.free_since(mark, keep);
        }
        Ok(())
    }

    fn use_step_pool(&mut self, fill: bool) -> Result<usize> {
        if self.pool.is_some() || self.capture.is_some() {
            return Err(err("the step pool is on already, or a capture runs"));
        }
        let mut p = StepPool::new();
        p.add_chunk(POOL_BASE, FIRST_CHUNK)?;
        let bytes = p.bytes();
        self.pool = Some(p);
        self.pool_fill = fill;
        Ok(bytes)
    }

    fn step_pool_report(&self) -> Value {
        self.pool.as_ref().map_or(Value::Null, |p| {
            let mut v = p.report();
            v["fill"] = json!(self.pool_fill);
            v
        })
    }

    fn sample_greedy(&mut self, logits: DevPtr, vocab: usize) -> Result<Sampled> {
        if self.capture.is_some() {
            return Err(err("the sampler inside the graph capture"));
        }
        if !self.symmetric {
            return Err(err("the sampler needs an S4 device"));
        }
        // The shim's ATen ops and torch's caching allocator run on torch's current stream.
        let st = self.streams();
        if st.torch_current != st.device {
            return Err(err(format!("sampler: torch's current stream ({}) is not the device's ({})", st.torch_current.name(), st.device.name())));
        }
        let row = self.read_u16(logits, vocab)?;
        self.log(json!({"call": "sampler", "ops": super::SAMPLER_OPS.to_vec(), "vocab": vocab, "k": super::TOP_LOGPROBS}));
        self.samples += 1;
        Ok(sample_host(&row))
    }

    fn sample_greedy_rows(&mut self, logits: DevPtr, rows: usize, vocab: usize) -> Result<Vec<Sampled>> {
        if self.capture.is_some() {
            return Err(err("the sampler inside the graph capture"));
        }
        if !self.symmetric {
            return Err(err("the sampler needs an S4 device"));
        }
        if rows == 0 {
            return Err(err("the batch sampler on no rows"));
        }
        let st = self.streams();
        if st.torch_current != st.device {
            return Err(err(format!("sampler: torch's current stream ({}) is not the device's ({})", st.torch_current.name(), st.device.name())));
        }
        let all = self.read_u16(logits, rows * vocab)?;
        self.log(json!({"call": "sampler_rows", "ops": super::SAMPLER_ROWS_OPS.to_vec(), "rows": rows, "vocab": vocab, "k": super::TOP_LOGPROBS}));
        self.samples += 1;
        Ok(all.chunks_exact(vocab).map(sample_host).collect())
    }

    fn rope_table(&mut self, rows: usize, dim: usize, theta: f64) -> Result<Vec<u16>> {
        if dim != ROPE_DIM {
            return Err(err(format!("the rotary table has {} columns, not {dim}", ROPE_DIM)));
        }
        Ok(super::backend::host_rope_table(rows, theta))
    }

    fn bind_row_sampler(&mut self, rows: usize, slots: u32) -> Result<usize> {
        if self.row_sampler.is_some() {
            return Err(err("the row sampler is bound already"));
        }
        if rows == 0 || slots == 0 {
            return Err(err("a row sampler needs rows and penalty slots"));
        }
        self.row_sampler = Some((rows, slots));
        Ok(0)
    }

    fn sample_rows(&mut self, logits: DevPtr, rows: usize, requests: &[crate::mimo::sampler::RowRequest]) -> Result<Vec<crate::mimo::sampler::RowDecision>> {
        use crate::mimo::sampler::{host_sample, validate, RowRequest, VOCAB};
        if self.capture.is_some() {
            return Err(err("the row sampler inside the graph capture"));
        }
        let (most, slots) = self.row_sampler.ok_or_else(|| err("the row sampler is not bound"))?;
        if requests.is_empty() || requests.len() > most {
            return Err(err(format!("{} rows to sample for a row sampler of {most}", requests.len())));
        }
        validate(rows, requests, slots)?;
        let vocab = VOCAB as usize;
        let mut widened = Vec::with_capacity(requests.len() * vocab);
        for r in requests {
            let row = self.read_u16(logits + (r.row as usize * vocab * 2) as u64, vocab)?;
            widened.extend(row.iter().map(|&b| f32::from_bits(u32::from(b) << 16)));
        }
        let compact: Vec<RowRequest> = requests.iter().enumerate().map(|(j, r)| RowRequest { row: j as u32, ..r.clone() }).collect();
        self.log(json!({"call": "row_sampler", "rows": requests.len()}));
        self.rows_sampled += requests.len();
        Ok(host_sample(&mut widened, vocab, &compact, &mut self.row_penalties))
    }

    fn widen_bf16(&mut self, src: DevPtr, dst: DevPtr, elems: usize) -> Result<()> {
        if self.record(FakeOp::Widen { src, dst, elems })? {
            return Ok(());
        }
        let v = self.read_u16(src, elems)?;
        self.write_f32(dst, &v.iter().map(|&b| f32::from_bits(u32::from(b) << 16)).collect::<Vec<_>>())?;
        self.log(json!({"call": "widen_bf16", "elems": elems}));
        Ok(())
    }

    fn draft_top1(&mut self, logits: DevPtr, rows: usize, vocab: usize, probs: DevPtr, p: DevPtr, index: DevPtr) -> Result<()> {
        self.shim_check("the draft token", rows)?;
        let x = self.read_f32(logits, rows * vocab)?;
        let mut all = Vec::with_capacity(rows * vocab);
        let (mut ps, mut ids) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        for row in x.chunks_exact(vocab) {
            let pr = crate::mimo::sampler::host_softmax(row, 1.0);
            let (i, v) = host_argmax(&pr);
            ps.push(v);
            ids.push(i as i64);
            all.extend(pr);
        }
        self.write_f32(probs, &all)?;
        self.write_f32(p, &ps)?;
        self.write(index, &ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        self.log(json!({"call": "draft_top1", "ops": ["softmax(dim=-1)", "max(dim=-1, keepdim=True)"], "rows": rows, "vocab": vocab}));
        Ok(())
    }

    fn embed_rows(&mut self, table: DevPtr, vocab: usize, ids: DevPtr, rows: usize, clamped: DevPtr, out: DevPtr) -> Result<()> {
        self.torch_capture_check("the draft embedding", rows)?;
        if self.record(FakeOp::Embed { table, vocab, ids, rows, clamped, out })? {
            return Ok(());
        }
        let x = self.read_i64(ids, rows)?;
        let c: Vec<i64> = x.iter().map(|&t| t.clamp(0, vocab as i64 - 1)).collect();
        self.write(clamped, &c.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
        let width = crate::mimo::layer0::HIDDEN * 2;
        let mut e = Vec::with_capacity(rows * width);
        for &t in &c {
            e.extend(self.read(table + t as u64 * width as u64, width)?);
        }
        self.write(out, &e)?;
        self.log(json!({"call": "embed_rows", "ops": ["clamp(0, vocab - 1)", "index_select(0)"], "rows": rows}));
        Ok(())
    }

    fn draft_top1_rows(&mut self, logits: DevPtr, rows: usize, vocab: usize, select: DevPtr, n: usize, picked: DevPtr, probs: DevPtr, p: DevPtr, index: DevPtr) -> Result<()> {
        self.torch_capture_check("the draft token rows", n)?;
        if n > rows {
            return Err(err(format!("the draft token of {n} of {rows} rows")));
        }
        if self.record(FakeOp::DraftRows { logits, rows, vocab, select, n, picked, probs, p, index })? {
            return Ok(());
        }
        let sel = self.read_i64(select, n)?;
        let mut rows_f = Vec::with_capacity(n * vocab * 4);
        for &r in &sel {
            if r < 0 || r as usize >= rows {
                return Err(err(format!("select row {r} of {rows}")));
            }
            rows_f.extend(self.read(logits + (r as usize * vocab * 4) as u64, vocab * 4)?);
        }
        self.write(picked, &rows_f)?;
        let x = self.read_f32(picked, n * vocab)?;
        let mut all = Vec::with_capacity(n * vocab);
        let (mut ps, mut ids) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for row in x.chunks_exact(vocab) {
            let pr = crate::mimo::sampler::host_softmax(row, 1.0);
            let (i, v) = host_argmax(&pr);
            ps.push(v);
            ids.push(i as i64);
            all.extend(pr);
        }
        self.write_f32(probs, &all)?;
        self.write_f32(p, &ps)?;
        self.write(index, &ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
        self.log(json!({"call": "draft_top1_rows", "ops": ["index(select)", "softmax(dim=-1)", "max(dim=-1, keepdim=True)"], "rows": rows, "n": n, "vocab": vocab}));
        Ok(())
    }

    fn torch_capture_pool(&mut self, begin: bool) -> Result<()> {
        if self.capture.is_none() {
            return Err(err("the torch capture pool outside a capture"));
        }
        if begin == self.torch_pool_open {
            return Err(err(if begin { "the torch capture pool is open already" } else { "the torch capture pool is not open" }));
        }
        self.torch_pool_open = begin;
        self.torch_pools += usize::from(begin);
        Ok(())
    }

    fn draft_graph_kernels(&self) -> bool {
        self.symmetric
    }

    /// The fake device's pools hold no bytes the host tier could copy (those past 64 MiB are not even backed):
    /// its host tier is the memory copier, one value a page, so a CPU run drives the tier's bookkeeping end to end.
    fn host_copier(&mut self, _regions: &super::host_tier::HostRegions, _ga_pages: u32, _swa_units: u32, _mtp: bool) -> std::result::Result<super::host_tier::AnyCopier, super::host_tier::CopierError> {
        Ok(super::host_tier::AnyCopier::new(super::host_tier::MemoryCopier::default()))
    }

    fn mtp_rotate(&mut self, r: &super::RotateLaunch) -> Result<()> {
        if self.record(FakeOp::Rotate(*r))? {
            return Ok(());
        }
        let starts = self.read_i32(r.extend_start_loc, r.bs)?;
        let lens = self.read_i32(r.extend_seq_lens, r.bs)?;
        let topk = self.read_i64(r.topk_index, r.bs)?;
        let sel = self.read_i64(r.select_index, r.bs)?;
        for i in 0..r.bs {
            let (st, n) = (starts[i] as usize, lens[i] as usize);
            if n == 0 {
                continue;
            }
            let ids = self.read_i64(r.input_ids + (st * 8) as u64, n)?;
            let shifted: Vec<i64> = ids[1..].to_vec();
            self.write(r.input_ids + (st * 8) as u64, &shifted.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>())?;
            self.write(r.input_ids + (sel[i] as u64) * 8, &topk[i].to_le_bytes())?;
        }
        self.log(json!({"call": "rotate_input_ids", "bs": r.bs, "select": true}));
        Ok(())
    }

    fn mtp_fill(&mut self, f: &super::FillLaunch) -> Result<()> {
        if self.capture.is_some() {
            return Err(err("the draft-extend prepare inside the graph capture"));
        }
        let variant = f.variant()?;
        let i32b = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let i64b = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        // Token rows: the sources below num_tokens, zeros up to max_num_token.
        let tail = f.max_num_token - f.num_tokens;
        let ids: Vec<i64> = self.read_i32(f.src_input_ids, f.num_tokens)?.into_iter().map(i64::from).chain(std::iter::repeat_n(0, tail)).collect();
        let pos: Vec<i64> = self.read_i64(f.src_positions, f.num_tokens)?.into_iter().chain(std::iter::repeat_n(0, tail)).collect();
        let loc: Vec<i64> = self.read_i64(f.src_out_cache_loc, f.num_tokens)?.into_iter().chain(std::iter::repeat_n(0, tail)).collect();
        self.write(f.input_ids, &i64b(&ids))?;
        self.write(f.positions, &i64b(&pos))?;
        self.write(f.out_cache_loc, &i64b(&loc))?;
        // Request rows.
        let src_sl = self.read_i64(f.src_seq_lens, f.raw_bs)?;
        let src_rpi = self.read_i64(f.src_req_pool_indices, f.raw_bs)?;
        let src_ncd = self.read_i32(f.src_num_correct_drafts, f.raw_bs)?;
        let src_nat = self.read_i32(f.src_num_accept_tokens, f.raw_bs)?;
        let mut sl = Vec::with_capacity(f.max_bs);
        let mut ncd = self.read_i32(f.num_correct_drafts, f.max_bs)?;
        let mut nat = self.read_i32(f.num_accept_tokens, f.max_bs)?;
        let mut rpi = self.read_i64(f.req_pool_indices, f.max_bs)?;
        let mut sel = self.read_i64(f.select_index, f.max_bs)?;
        for i in 0..f.max_bs {
            let real = i < f.raw_bs;
            sl.push(if real { src_sl[i] as i32 } else { f.seq_len_fill_value as i32 });
            if real {
                rpi[i] = src_rpi[i];
                ncd[i] = src_ncd[i];
            }
            if i < f.bs {
                nat[i] = if real { src_nat[i] } else { -1 };
                sel[i] = (i * f.num_tokens_per_bs + f.num_front_tokens) as i64 + i64::from(ncd[i]);
            }
        }
        self.write(f.seq_lens, &i32b(&sl))?;
        self.write(f.req_pool_indices, &i64b(&rpi))?;
        self.write(f.num_correct_drafts, &i32b(&ncd))?;
        self.write(f.num_accept_tokens, &i32b(&nat))?;
        self.write(f.select_index, &i64b(&sel))?;
        let g = vec![(f.bs * f.num_tokens_per_bs) as i32; f.num_global];
        self.write(f.global_num_tokens, &i32b(&g))?;
        self.write(f.global_num_tokens_for_logprob, &i32b(&g))?;
        let h = self.read(f.src_hidden_states, f.num_tokens * f.hidden * 2)?;
        self.write(f.hidden_states, &h)?;
        self.log(json!({"call": "fill_draft_extend_prepare_buffers", "variant": variant, "grid": f.grid()}));
        Ok(())
    }

    fn argmax_f32(&mut self, logits: DevPtr, rows: usize, vocab: usize, index: DevPtr) -> Result<()> {
        self.shim_check("the argmax", rows)?;
        let x = self.read_f32(logits, rows * vocab)?;
        let ids: Vec<u8> = x.chunks_exact(vocab).flat_map(|row| (host_argmax(row).0 as i64).to_le_bytes()).collect();
        self.write(index, &ids)?;
        self.log(json!({"call": "argmax_f32", "ops": ["argmax(dim=-1)"], "rows": rows, "vocab": vocab}));
        Ok(())
    }

    fn temperature_softmax(&mut self, logits: DevPtr, temperatures: DevPtr, rows: usize, vocab: usize, probs: DevPtr) -> Result<()> {
        self.shim_check("the softmax", rows)?;
        let x = self.read_f32(logits, rows * vocab)?;
        let t = self.read_f32(temperatures, rows)?;
        let out: Vec<f32> = x.chunks_exact(vocab).zip(&t).flat_map(|(row, &t)| crate::mimo::sampler::host_softmax(row, t)).collect();
        self.write_f32(probs, &out)?;
        self.log(json!({"call": "temperature_softmax", "ops": ["div(temperatures)", "softmax(dim=-1)"], "rows": rows, "vocab": vocab}));
        Ok(())
    }

    fn edit_rows_f32(
        &mut self,
        logits: DevPtr,
        rows: usize,
        requests: &[crate::mimo::sampler::RowRequest],
        chains: &[crate::mimo::sampler::DraftPenalties],
    ) -> Result<()> {
        use crate::mimo::sampler::{host_verify_edits, validate, validate_chains, VOCAB};
        if self.capture.is_some() {
            return Err(err("the verify's logit edits inside the graph capture"));
        }
        let (_, slots) = self.row_sampler.ok_or_else(|| err("the row sampler is not bound"))?;
        validate(rows, requests, slots)?;
        validate_chains(rows, requests, chains, slots)?;
        let vocab = VOCAB as usize;
        let mut x = self.read_f32(logits, rows * vocab)?;
        host_verify_edits(&mut x, vocab, requests, chains, &mut self.row_penalties);
        if self.edit_fault {
            if let Some(v) = x.iter_mut().find(|v| v.is_finite()) {
                *v = f32::from_bits(v.to_bits() ^ 1);
            }
        }
        self.write_f32(logits, &x)?;
        self.log(json!({"call": "verify_edits", "rows": requests.len(), "draft_penalties": chains.len()}));
        Ok(())
    }

    fn read_penalty_slot(&mut self, slot: u32) -> Result<crate::mimo::sampler::HostState> {
        let (_, slots) = self.row_sampler.ok_or_else(|| err("the row sampler is not bound"))?;
        if slot >= slots {
            return Err(err(format!("penalty slot {slot} of {slots}")));
        }
        let vocab = crate::mimo::sampler::VOCAB as usize;
        Ok(self.row_penalties.slot(slot).cloned().unwrap_or_else(|| crate::mimo::sampler::host_fresh(vocab)))
    }

    fn spec_logprobs(&mut self, l: &super::SpecLogprobs) -> Result<()> {
        self.shim_check("the verify logprobs", l.m)?;
        if l.top == 0 || l.top > l.vocab {
            return Err(err("bad verify logprob arguments"));
        }
        let x = self.read_f32(l.logits, l.rows * l.vocab)?;
        let index = self.read_i64(l.index, l.m)?;
        let t = self.read_f32(l.temps, l.m)?;
        let predict = self.read_i32(l.predict, l.rows)?;
        let (mut chosen, mut values, mut ids) = (Vec::with_capacity(l.m), Vec::with_capacity(l.m * l.top), Vec::with_capacity(l.m * l.top));
        for (j, &row) in index.iter().enumerate() {
            let row = usize::try_from(row).ok().filter(|&r| r < l.rows).ok_or_else(|| err("a verify logprob row outside the logits"))?;
            let lp = crate::mimo::sampler::host_log_softmax(&x[row * l.vocab..(row + 1) * l.vocab], t[j]);
            let p = usize::try_from(predict[row]).ok().filter(|&p| p < l.vocab).ok_or_else(|| err("a verify token outside the vocabulary"))?;
            chosen.push(lp[p]);
            // The top by value, ties by the lower id (a total order: the selection is the full sort's head).
            let by_value = |a: &usize, b: &usize| lp[*b].total_cmp(&lp[*a]).then(a.cmp(b));
            let mut order: Vec<usize> = (0..l.vocab).collect();
            order.select_nth_unstable_by(l.top - 1, by_value);
            order[..l.top].sort_by(by_value);
            for &i in order.iter().take(l.top) {
                values.push(lp[i]);
                ids.push(i as i64);
            }
        }
        if self.logprob_fault {
            chosen[0] += 0.01;
        }
        self.write_f32(l.chosen, &chosen)?;
        self.write_f32(l.values, &values)?;
        self.write(l.ids, &ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        self.log(json!({"call": "spec_logprobs", "ops": ["index", "div(temperatures)", "log_softmax(dim=-1)", "clamp_(min=finfo.min)", "gather", "topk"], "rows": l.m}));
        Ok(())
    }

    fn top_k_renorm(&mut self, probs: DevPtr, rows: usize, vocab: usize, top_k: DevPtr, out: DevPtr) -> Result<()> {
        if self.capture.is_some() {
            return Err(err("the top-k renormalization inside the graph capture"));
        }
        let x = self.read_f32(probs, rows * vocab)?;
        let k = self.read_i32(top_k, rows)?;
        let y: Vec<f32> = x.chunks_exact(vocab).zip(&k).flat_map(|(row, &k)| host_keep_renorm(row, |sorted| if k <= 0 { sorted.len() } else { (k as usize).min(sorted.len()) })).collect();
        self.write_f32(out, &y)?;
        self.log(json!({"call": "top_k_renorm", "rows": rows, "vocab": vocab}));
        Ok(())
    }

    fn top_p_renorm(&mut self, probs: DevPtr, rows: usize, vocab: usize, top_p: DevPtr, out: DevPtr) -> Result<()> {
        if self.capture.is_some() {
            return Err(err("the top-p renormalization inside the graph capture"));
        }
        let x = self.read_f32(probs, rows * vocab)?;
        let tp = self.read_f32(top_p, rows)?;
        let y: Vec<f32> = x
            .chunks_exact(vocab)
            .zip(&tp)
            .flat_map(|(row, &p)| {
                host_keep_renorm(row, |sorted| {
                    let mut mass = 0f64;
                    sorted.iter().position(|&v| {
                        mass += f64::from(v);
                        mass >= f64::from(p)
                    }).map_or(sorted.len(), |i| i + 1)
                })
            })
            .collect();
        self.write_f32(out, &y)?;
        self.log(json!({"call": "top_p_renorm", "rows": rows, "vocab": vocab}));
        Ok(())
    }

    fn min_p_renorm(&mut self, probs: DevPtr, rows: usize, vocab: usize, min_p: DevPtr) -> Result<()> {
        if self.capture.is_some() {
            return Err(err("the min-p renormalization inside the graph capture"));
        }
        let mut x = self.read_f32(probs, rows * vocab)?;
        let m = self.read_f32(min_p, rows)?;
        for (row, &m) in x.chunks_exact_mut(vocab).zip(&m) {
            mimo26f_sampling_cuda::min_p_renorm_reference(row, m);
        }
        self.write_f32(probs, &x)?;
        self.log(json!({"call": "min_p_renorm", "rows": rows, "vocab": vocab}));
        Ok(())
    }

    fn timing_pad(&mut self, cycles: i64) -> Result<&'static str> {
        if self.capture.is_some() {
            return Err(err("a timing pad inside the graph capture"));
        }
        self.log(json!({"call": "timing_pad", "cycles": cycles}));
        Ok("none")
    }

    fn timing_mark(&mut self) -> Result<usize> {
        if self.capture.is_some() {
            return Err(err("a timing event inside the graph capture"));
        }
        self.timing_marks += 1;
        Ok(self.timing_marks - 1)
    }

    fn timing_elapsed_ms(&mut self, from: usize, to: usize) -> Result<Option<f64>> {
        if from >= self.timing_marks || to >= self.timing_marks {
            return Err(err("timing: an unknown mark"));
        }
        Ok(None)
    }

    fn timing_clear(&mut self) {
        self.timing_marks = 0;
    }

    fn replay(&mut self) -> Result<()> {
        if self.capture.is_some() {
            return Err(err("replay inside the capture"));
        }
        let key = self.graph_key.max(1);
        let ops = self.graphs.get(&key).cloned().ok_or_else(|| err(format!("no captured graph of key {key}")))?;
        self.replaying = true;
        let ran = ops.into_iter().try_for_each(|op| self.run_op(op));
        self.replaying = false;
        ran?;
        self.replays += 1;
        Ok(())
    }
}

impl FakeDevice {
    /// Checks the stream `op` would launch on, then records `op` when capturing (true), else leaves it to
    /// the caller to run (false). While capturing, a launch on any other stream than the capturing one is
    /// refused (CUDA's capture rules, see [`capture_violation`]); outside a capture, one that CUDA would not
    /// order with the device's stream. A graph replay's launches run on the graph's stream unchecked.
    fn record(&mut self, op: FakeOp) -> Result<bool> {
        if self.replaying {
            return Ok(false);
        }
        let st = self.streams();
        let on = st.resolve(op.stream_source());
        *self.launch_streams.entry(on.name()).or_default() += 1;
        let violation = match self.capture {
            Some(_) => capture_violation(on, st.device),
            None => eager_violation(on, st.device),
        };
        if let Some(v) = violation {
            return Err(err(format!("{} ({} stream): {v}", op.label(), op.stream_source().name())));
        }
        // The library's own allocations (and their frees) go to the allocator's stream: held to the same
        // rules as a launch, since the launch uses the memory.
        if op.env_allocates() {
            let a = st.allocator;
            *self.alloc_streams.entry(a.name()).or_default() += 1;
            let violation = match self.capture {
                Some(_) => capture_violation(a, st.device),
                None => eager_violation(a, st.device),
            };
            if let Some(v) = violation {
                return Err(err(format!("{} (environment allocator, cudaMallocAsync on {}): {v}", op.label(), a.name())));
            }
        }
        match self.capture.as_mut() {
            Some(ops) => {
                ops.push(op);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Appends a launch description to the call log (once per distinct description; a launch of a graph
    /// replay is distinct from the same launch run directly).
    fn log(&mut self, mut v: Value) {
        if self.replaying {
            if let Some(o) = v.as_object_mut() {
                o.insert("graph".into(), Value::Bool(true));
            }
        }
        if self.log_calls && self.call_keys.insert(v.to_string()) {
            self.call_log.push(v);
        }
    }

    /// The launches the selected key's captured graph holds.
    pub fn graph_len(&self) -> usize {
        self.graphs.get(&self.graph_key.max(1)).map_or(0, Vec::len)
    }

    fn run_op(&mut self, op: FakeOp) -> Result<()> {
        match op {
            FakeOp::Call(entry, args) => self.call(entry, &mut Frame::new(args)),
            FakeOp::Copy2d { dst, dst_pitch, src, src_pitch, width, rows } => self.copy_2d(dst, dst_pitch, src, src_pitch, width, rows),
            FakeOp::Memset { dst, bytes } => self.memset_zero(dst, bytes),
            FakeOp::Router(r) => self.router_topk(&r),
            FakeOp::VScale { src, src_stride, dst, rows, cols } => self.v_scale(src, src_stride, dst, rows, cols),
            FakeOp::Gemm(g) => self.gemm_bf16(&g).map(|_| ()),
            FakeOp::Tgv { a, w, c, m } => self.tgv_oproj(a, w, c, m),
            FakeOp::AllReduce { input, out, elems } => self.all_reduce(input, out, elems),
            FakeOp::ReduceScatterv { input, out, sizes, cols } => self.reduce_scatterv(input, out, &sizes, cols),
            FakeOp::NcclAllReduce { buf, elems } => self.nccl_all_reduce(buf, elems),
            FakeOp::Widen { src, dst, elems } => self.widen_bf16(src, dst, elems),
            FakeOp::Embed { table, vocab, ids, rows, clamped, out } => self.embed_rows(table, vocab, ids, rows, clamped, out),
            FakeOp::DraftRows { logits, rows, vocab, select, n, picked, probs, p, index } => self.draft_top1_rows(logits, rows, vocab, select, n, picked, probs, p, index),
            FakeOp::Rotate(r) => self.mtp_rotate(&r),
        }
    }

    fn call_made(&mut self, entry: Entry, frame: &mut Frame) -> Result<()> {
        let pair = Any { type_index: FAKE_ARRAY_TYPE_INDEX, pad: 0, value: 0x5eed };
        let has_pair = frame.args.iter().any(|a| matches!(a, super::ffi::Arg::NonePair));
        let anys = frame.marshal(0, has_pair.then_some(pair)).to_vec();
        let seen = unsafe { decode(&anys) };
        self.check(entry, &seen)?;
        self.calls.push((entry.role(), seen.len()));
        self.run(entry, &seen, &anys)
    }
}

/// The custom all-reduce `2shot_push` on bf16 buffers, one per rank, as the competitor's kernel computes it:
/// the buffer is cut into `world` chunks of `div_ceil(vectors, world)` 16-byte vectors; chunk c is reduced on
/// rank c from its own input as is plus the other ranks' pushes, in which every 4-byte atom (a bf16 pair)
/// equal to 0 is rewritten to `0x00008000`; the reduced pair is rewritten the same way before it is
/// stored. Sums are fp32 in rank order, rounded once to bf16 (exact, and order-free, while at most one rank
/// contributes nonzero values, which is the case of every DP gather).
pub fn two_shot_push_host(inputs: &[Vec<u16>]) -> Vec<u16> {
    let world = inputs.len();
    let elems = inputs[0].len();
    assert!(inputs.iter().all(|v| v.len() == elems) && elems.is_multiple_of(8), "equal buffers of whole 16-byte vectors");
    let chunk = (elems / 8).div_ceil(world) * 8;
    let mut out = vec![0u16; elems];
    for pair in 0..elems / 2 {
        let reducer = (2 * pair) / chunk;
        let mut acc: Option<(f32, f32)> = None;
        for (r, v) in inputs.iter().enumerate() {
            let (mut lo, hi) = (v[2 * pair], v[2 * pair + 1]);
            if r != reducer && lo == 0 && hi == 0 {
                lo = 0x8000;
            }
            let (a, b) = (bf16_to_f32(lo), bf16_to_f32(hi));
            acc = Some(match acc {
                None => (a, b),
                Some((x, y)) => (x + a, y + b),
            });
        }
        let (x, y) = acc.expect("world >= 1");
        let (mut lo, hi) = (f32_to_bf16(x), f32_to_bf16(y));
        if lo == 0 && hi == 0 {
            lo = 0x8000;
        }
        out[2 * pair] = lo;
        out[2 * pair + 1] = hi;
    }
    out
}

/// The custom all-reduce `1shot_push` on bf16 buffers, one per rank, as the competitor's kernel computes it:
/// every rank pushes its whole buffer to every rank (itself included) with each 4-byte atom (a bf16 pair)
/// equal to 0 rewritten to `0x00008000` (`Lamport::clear_pos_zero`); each rank sums the 8 pushes in rank
/// order (fp32, one rounding to bf16) and stores the sum as is (no rewrite after the reduction).
pub fn one_shot_push_host(inputs: &[Vec<u16>]) -> Vec<u16> {
    let elems = inputs[0].len();
    assert!(inputs.iter().all(|v| v.len() == elems) && elems.is_multiple_of(8), "equal buffers of whole 16-byte vectors");
    let mut out = vec![0u16; elems];
    for pair in 0..elems / 2 {
        let mut acc: Option<(f32, f32)> = None;
        for v in inputs {
            let (mut lo, hi) = (v[2 * pair], v[2 * pair + 1]);
            if lo == 0 && hi == 0 {
                lo = 0x8000;
            }
            let (a, b) = (bf16_to_f32(lo), bf16_to_f32(hi));
            acc = Some(match acc {
                None => (a, b),
                Some((x, y)) => (x + a, y + b),
            });
        }
        let (x, y) = acc.expect("world >= 1");
        out[2 * pair] = f32_to_bf16(x);
        out[2 * pair + 1] = f32_to_bf16(y);
    }
    out
}

/// One root's share of pynccl's grouped `reduce_scatterv` in the order of a ring `0..world-1` ending at the
/// root, each hop one bf16 add (fp32 add, one rounding). A rehearsal stand-in: NCCL's order is not
/// reproduced here and the GPU run is the verdict.
pub fn ring_reduce_host(parts: &[Vec<u16>], root: usize) -> Vec<u16> {
    let world = parts.len();
    let mut acc = parts[(root + 1) % world].clone();
    for k in 2..=world {
        let p = &parts[(root + k) % world];
        for (a, &b) in acc.iter_mut().zip(p) {
            *a = f32_to_bf16(bf16_to_f32(*a) + bf16_to_f32(b));
        }
    }
    acc
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bytes_u16(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

impl FakeDevice {
    /// Exchanges this rank's bytes with every rank under a fresh name; returns all ranks' bytes.
    fn exchange(&mut self, tag: &str, data: &[u8]) -> Result<Vec<Vec<u8>>> {
        let c = self.comm.as_mut().ok_or_else(|| err("comm_init first"))?;
        c.seq += 1;
        let name = format!("{tag}{}", c.seq);
        c.rdv.publish(&name, data)?;
        let all = c.rdv.gather(&name)?;
        c.rdv.barrier(&format!("{name}done"))?;
        c.rdv.remove(&name);
        Ok(all)
    }
}

impl Comm for FakeDevice {
    fn comm_init(&mut self, rdv: &Rendezvous) -> Result<()> {
        let object = Any { type_index: FAKE_COMM_TYPE_INDEX, pad: 0, value: self.new_object(FakeObject::Communicator) };
        self.comm = Some(FakeComm { rdv: rdv.clone(), seq: 0, object });
        if self.symmetric {
            self.log(super::backend::communicator_desc(rdv.world));
        }
        rdv.barrier("commready")
    }

    fn all_reduce(&mut self, input: DevPtr, out: DevPtr, elems: usize) -> Result<()> {
        if self.record(FakeOp::AllReduce { input, out, elems })? {
            return Ok(());
        }
        let comm = self.comm.as_ref().ok_or_else(|| err("comm_init first"))?.object;
        if !elems.is_multiple_of(HIDDEN) {
            return Err(err("all_reduce: the gathered buffer is whole rows"));
        }
        let view = TensorArg::contiguous(input, Dt::Bf16, &[(elems / HIDDEN) as i64, HIDDEN as i64]);
        let algo = super::backend::custom_all_reduce_algo(elems * 2);
        if algo == Some("2shot_pull") && !self.symmetric {
            return Err(err(format!("all_reduce: a {}-byte gather needs the pull plane (the symmetric communicator)", elems * 2)));
        }
        let args = all_reduce_args(comm, &view)
            .ok_or_else(|| err(format!("all_reduce: a {}-byte gather is above the custom all-reduce", elems * 2)))?;
        self.call(Entry::AllReduce, &mut Frame::new(args))?;
        let mine = self.read(input, elems * 2)?;
        let all: Vec<Vec<u16>> = self.exchange("ar", &mine)?.iter().map(|b| bytes_u16(b)).collect();
        if all.iter().any(|v| v.len() != elems) {
            return Err(err("all_reduce: the ranks' buffers differ in size"));
        }
        let reduced = if algo == Some("1shot_push") { one_shot_push_host(&all) } else { two_shot_push_host(&all) };
        self.write(out, &u16_bytes(&reduced))
    }

    fn nccl_all_reduce(&mut self, buf: DevPtr, elems: usize) -> Result<()> {
        if self.capture.is_some() {
            return Err(err("the NCCL all-reduce inside the graph capture"));
        }
        if self.record(FakeOp::NcclAllReduce { buf, elems })? {
            return Ok(());
        }
        if super::backend::custom_all_reduce_algo(elems * 2).is_some() {
            return Err(err(format!("nccl_all_reduce: a {}-byte gather belongs to the custom all-reduce", elems * 2)));
        }
        self.log(json!({"call": "nccl_all_reduce", "nccl": super::cuda_s2::nccl_all_reduce_desc(elems)}));
        let mine = self.read(buf, elems * 2)?;
        let all: Vec<Vec<u16>> = self.exchange("nar", &mine)?.iter().map(|b| bytes_u16(b)).collect();
        if all.iter().any(|v| v.len() != elems) {
            return Err(err("nccl_all_reduce: the ranks' buffers differ in size"));
        }
        // Every rank ends with the same sum (fp32, rounded once per addition, rank order from 1).
        self.write(buf, &u16_bytes(&ring_reduce_host(&all, 0)))
    }

    fn reduce_scatterv(&mut self, input: DevPtr, out: DevPtr, sizes: &[usize], cols: usize) -> Result<()> {
        if self.record(FakeOp::ReduceScatterv { input, out, sizes: sizes.to_vec(), cols })? {
            return Ok(());
        }
        self.log(json!({"call": "reduce_scatterv", "sizes": sizes, "cols": cols, "nccl": super::cuda_s2::nccl_reduce_desc(sizes, cols)}));
        let rank = self.comm.as_ref().ok_or_else(|| err("comm_init first"))?.rdv.rank;
        let total: usize = sizes.iter().sum();
        let mine = self.read(input, total * cols * 2)?;
        let all = self.exchange("rs", &mine)?;
        if all.iter().any(|v| v.len() != mine.len()) {
            return Err(err("reduce_scatterv: the ranks' inputs differ in size"));
        }
        let offset: usize = sizes[..rank].iter().sum();
        let n = sizes[rank] * cols;
        if n == 0 {
            return Ok(());
        }
        let parts: Vec<Vec<u16>> = all.iter().map(|b| bytes_u16(&b[offset * cols * 2..offset * cols * 2 + n * 2])).collect();
        self.write(out, &u16_bytes(&ring_reduce_host(&parts, rank)))
    }
}

/// A host stand-in of the sampler on one bf16 logits row (rehearsals): the row widened to f32, the first
/// maximum, `log_softmax` in f64 rounded to f32, clamped, the 20 largest (ties to the lower id). Not torch's
/// arithmetic; the device run uses the shim.
pub fn sample_host(row: &[u16]) -> Sampled {
    let x: Vec<f32> = row.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut id = 0usize;
    for (i, &v) in x.iter().enumerate() {
        if v > x[id] {
            id = i;
        }
    }
    let max = x[id] as f64;
    let lse = max + x.iter().map(|&v| ((v as f64) - max).exp()).sum::<f64>().ln();
    // The clamp leaves a NaN as it is, as torch's does.
    let clamp = |v: f32| if v < f32::MIN { f32::MIN } else { v };
    let lp: Vec<f32> = x.iter().map(|&v| clamp((v as f64 - lse) as f32)).collect();
    let mut order: Vec<usize> = (0..lp.len()).collect();
    order.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]).then(a.cmp(&b)));
    let top = order.iter().take(super::TOP_LOGPROBS).map(|&i| (i as i64, lp[i].to_bits())).collect();
    Sampled { id: id as i64, chosen_bits: lp[id].to_bits(), top }
}

/// `0.707f64 as f32`, the value the CUDA kernel multiplies by.
pub const V_SCALE_F32: f32 = 0.707f64 as f32;

/// ATen's `v * 0.707` on one bf16 value: the Python float read as f32 (0x3F34FDF4; a CPU scalar of a CUDA op
/// is not cast to bf16 first), the product in f32, one round to nearest even back to bf16 (NaN to the
/// canonical 0x7fff, as `__float2bfloat16` does).
/// The first maximum of a row and its value (the stand-in of `torch.max` / `torch.argmax`).
fn host_argmax(row: &[f32]) -> (usize, f32) {
    row.iter().enumerate().fold((0, f32::NEG_INFINITY), |best, (i, &v)| if v > best.1 { (i, v) } else { best })
}

/// A row with only its `keep(sorted)` largest values, renormalized to sum 1 (the stand-in of the
/// renormalization kernels; `sorted` is the row in descending order).
fn host_keep_renorm(row: &[f32], keep: impl Fn(&[f32]) -> usize) -> Vec<f32> {
    let mut sorted = row.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let n = keep(&sorted).max(1);
    let pivot = sorted[n - 1];
    let kept: f64 = row.iter().filter(|&&v| v >= pivot).map(|&v| f64::from(v)).sum();
    row.iter().map(|&v| if v >= pivot && kept > 0.0 { (f64::from(v) / kept) as f32 } else { 0.0 }).collect()
}

pub fn v_scale_host(x: u16) -> u16 {
    let p = bf16_to_f32(x) * V_SCALE_F32;
    if p.is_nan() {
        0x7fff
    } else {
        f32_to_bf16(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mimo::device::backend::{act_quant_args, fp8_gemm_args, kv_store_args, rmsnorm_args};
    use crate::mimo::device::ffi::{Arg, TensorArg};
    use crate::mimo::device::streams::{StreamPlan, CONTROL_ALLOCATOR_STREAMS, CONTROL_PER_THREAD_STREAMS};
    use crate::mimo::device::{triton_class, FillLaunch, RotateLaunch};

    fn gemm_op() -> FakeOp {
        FakeOp::Gemm(BlasGemm {
            path: crate::mimo::device::BlasPath::GemmEx,
            m: 256,
            n: 8,
            k: 4096,
            a: 0,
            lda: 4096,
            b: 0,
            ldb: 4096,
            c: 0,
            ldc: 256,
            workspace_bytes: 1 << 25,
            out: BlasOut::F32,
        })
    }

    #[test]
    fn the_engine_streams_capture_every_launch() {
        let mut d = FakeDevice::new();
        assert!(!d.record(FakeOp::Call(Entry::Fp8Gemm, vec![])).unwrap());
        d.begin_capture().unwrap();
        for op in [FakeOp::Call(Entry::Fp8Gemm, vec![]), FakeOp::Call(Entry::RmsNorm, vec![]), gemm_op()] {
            assert!(d.record(op).unwrap());
        }
        d.end_capture().unwrap();
        assert_eq!(d.launch_streams.keys().copied().collect::<Vec<_>>(), vec!["the device's non-blocking stream"]);
    }

    #[test]
    fn the_timing_primitives_count_marks_and_measure_nothing() {
        let mut d = FakeDevice::new();
        assert_eq!(d.timing_pad(4_000_000).unwrap(), "none");
        let (a, b) = (d.timing_mark().unwrap(), d.timing_mark().unwrap());
        assert_eq!((a, b), (0, 1));
        assert_eq!(d.timing_elapsed_ms(a, b).unwrap(), None);
        assert!(d.timing_elapsed_ms(a, 2).is_err(), "an unknown mark");
        d.timing_clear();
        assert_eq!(d.timing_mark().unwrap(), 0, "the marks start over");
        d.begin_capture().unwrap();
        assert!(d.timing_pad(1).is_err() && d.timing_mark().is_err(), "nothing is timed inside a capture");
        assert!(d.record(FakeOp::Call(Entry::RmsNorm, vec![])).unwrap());
        d.end_capture().unwrap();
    }

    #[test]
    fn the_first_s3_binary_streams_fail_as_the_card_did() {
        let mut d = FakeDevice::new();
        d.set_stream_plan(CONTROL_PER_THREAD_STREAMS);
        // Eagerly, DeepGEMM on the legacy stream is ordered with the blocking per-thread stream.
        assert!(!d.record(FakeOp::Call(Entry::Fp8Gemm, vec![])).unwrap());
        d.begin_capture().unwrap();
        assert!(d.record(FakeOp::Call(Entry::RmsNorm, vec![])).unwrap());
        let e = d.record(FakeOp::Call(Entry::Fp8Gemm, vec![])).unwrap_err().to_string();
        assert!(e.contains("deepgemm") && e.contains("CUDA_ERROR_STREAM_CAPTURE_IMPLICIT (906)"), "{e}");
        assert!(d.end_capture().unwrap_err().to_string().contains("blocking"));
    }

    #[test]
    fn the_second_s3_binary_allocator_is_refused() {
        let mut d = FakeDevice::new();
        d.set_stream_plan(CONTROL_ALLOCATOR_STREAMS);
        assert!(!d.record(FakeOp::Call(Entry::Fp8Gemm, vec![])).unwrap());
        let ar = || FakeOp::AllReduce { input: 0, out: 0, elems: 8 * 4096 };
        let e = d.record(ar()).unwrap_err().to_string();
        assert!(e.contains("custom_all_reduce (environment allocator") && e.contains("not ordered"), "{e}");
        d.begin_capture().unwrap();
        let e = d.record(ar()).unwrap_err().to_string();
        assert!(e.contains("environment allocator") && e.contains("would not be in the graph"), "{e}");
        // The engine's allocator is on the device's stream.
        let mut d = FakeDevice::new();
        assert!(!d.record(ar()).unwrap());
        d.begin_capture().unwrap();
        assert!(d.record(ar()).unwrap());
        assert_eq!(d.alloc_streams.keys().copied().collect::<Vec<_>>(), vec!["the device's non-blocking stream"]);
    }

    #[test]
    fn a_launch_off_the_device_stream_is_refused() {
        let mut d = FakeDevice::new();
        d.set_stream_plan(StreamPlan { nonblocking: true, tvm_ffi_env: false, torch_current: true, allocator_env: false });
        assert!(d.record(gemm_op()).is_ok());
        let e = d.record(FakeOp::Call(Entry::RmsNorm, vec![])).unwrap_err().to_string();
        assert!(e.contains("not ordered"), "{e}");
        d.begin_capture().unwrap();
        let e = d.record(FakeOp::Call(Entry::RmsNorm, vec![])).unwrap_err().to_string();
        assert!(e.contains("would not be in the graph"), "{e}");
    }

    /// A step's memory from the pool: blocks come back and are handed out again, filled or not; a block used
    /// after it came back, or run past, is refused, and so is one handed out while its bytes are in use.
    #[test]
    fn the_step_pool_hands_out_no_byte_twice_and_none_after_it_came_back() {
        for fill in [false, true] {
            let mut d = FakeDevice::new();
            let weight = d.alloc(4096).unwrap();
            assert!(d.step_pool_report().is_null());
            assert_eq!(d.use_step_pool(fill).unwrap(), FIRST_CHUNK);
            assert!(d.use_step_pool(fill).is_err(), "on already");
            let mark = d.alloc_mark();
            let (a, residual, b) = (d.alloc(1000).unwrap(), d.alloc(64).unwrap(), d.alloc(1).unwrap());
            assert_eq!(d.read(a, 1000).unwrap(), vec![if fill { 0xff } else { 0xa5 }; 1000]);
            d.write(a, &[1; 1000]).unwrap();
            d.write(residual, &[2; 64]).unwrap();
            assert!(d.read(a, 1001).is_err(), "past the block");
            d.recycle(mark, &[residual]).unwrap();
            for p in [a, b] {
                assert!(d.read(p, 1).is_err(), "used after it came back");
            }
            assert_eq!(d.read(residual, 64).unwrap(), vec![2; 64]);
            let again = d.alloc(600).unwrap();
            assert_eq!(again, a, "handed out again");
            assert_eq!(d.read(again, 600).unwrap(), vec![if fill { 0xff } else { 0xa5 }; 600], "with nothing of the block before");
            // A capture's memory is the graph's own.
            d.begin_capture().unwrap();
            let held = d.alloc(128).unwrap();
            d.recycle(mark, &[]).unwrap();
            d.memset_zero(held, 128).unwrap();
            d.end_capture().unwrap();
            assert_eq!(d.read(again, 1).unwrap().len(), 1, "nothing comes back inside a capture");
            d.release_to(mark).unwrap();
            assert!(d.read(again, 1).is_err() && d.read(residual, 1).is_err());
            assert!(d.read(held, 128).is_ok() && d.read(weight, 4096).is_ok());
            // A pool that hands out bytes someone holds.
            let p = d.alloc(4096).unwrap();
            d.mem.remove(&p);
            d.mem.insert(p + 512, vec![0; 16]);
            d.pool.as_mut().unwrap().release(mark, &[]);
            let e = d.alloc(4096).unwrap_err().to_string();
            assert!(e.contains("handed out"), "{e}");
        }
    }

    /// Without a pool a recycled allocation is gone for good (its address is never reused), so a pointer kept
    /// by mistake always shows.
    #[test]
    fn a_recycled_allocation_is_gone() {
        let mut d = FakeDevice::new();
        let before = d.alloc(16).unwrap();
        let mark = d.alloc_mark();
        let (a, keep) = (d.alloc(16).unwrap(), d.alloc(16).unwrap());
        d.recycle(mark, &[keep]).unwrap();
        assert!(d.read(a, 1).is_err());
        assert!(d.read(before, 16).is_ok() && d.read(keep, 16).is_ok());
        assert!(d.alloc(16).unwrap() > keep);
    }

    #[test]
    fn a_wrong_frame_is_refused_before_it_runs() {
        let mut d = FakeDevice::new();
        let x = d.alloc(4 * 4096 * 2).unwrap();
        let w = d.alloc(4096 * 2).unwrap();
        let y = d.alloc(4 * 4096 * 2).unwrap();
        let xv = TensorArg::contiguous(x, Dt::Bf16, &[4, 4096]);
        let yv = TensorArg::contiguous(y, Dt::Bf16, &[4, 4096]);
        d.call(Entry::RmsNorm, &mut Frame::new(rmsnorm_args(&xv, w, &yv, 1e-6))).unwrap();
        // Arity.
        let mut short = rmsnorm_args(&xv, w, &yv, 1e-6);
        short.pop();
        assert!(d.call(Entry::RmsNorm, &mut Frame::new(short)).is_err());
        // Output aliasing the input.
        assert!(d.call(Entry::RmsNorm, &mut Frame::new(rmsnorm_args(&xv, w, &xv, 1e-6))).is_err());
        // Out of bounds.
        let big = TensorArg::contiguous(x, Dt::Bf16, &[5, 4096]);
        assert!(d.call(Entry::RmsNorm, &mut Frame::new(rmsnorm_args(&big, w, &yv, 1e-6))).is_err());
        // Wrong dtype for the quant scales.
        let q = d.alloc(4 * 4096).unwrap();
        let s = d.alloc(4 * 8 * 4).unwrap();
        let mut a = act_quant_args(&xv, q, s);
        a[2] = Arg::Tensor(TensorArg::contiguous(s, Dt::F32, &[4, 8]));
        assert!(d.call(Entry::ActQuant, &mut Frame::new(a)).is_err());
        d.call(Entry::ActQuant, &mut Frame::new(act_quant_args(&xv, q, s))).unwrap();
        // GEMM with a row-major weight scale is refused.
        let (b, sb, out) = (d.alloc(64 * 4096).unwrap(), d.alloc(64 * 8 * 4).unwrap(), d.alloc(4 * 64 * 2).unwrap());
        d.call(Entry::Fp8Gemm, &mut Frame::new(fp8_gemm_args(q, s, b, sb, out, 4, 64, 4096))).unwrap();
        let mut bad = fp8_gemm_args(q, s, b, sb, out, 4, 64, 4096);
        bad[3] = Arg::Tensor(TensorArg::contiguous(sb, Dt::I32, &[64, 8]));
        assert!(d.call(Entry::Fp8Gemm, &mut Frame::new(bad)).is_err());
    }

    #[test]
    fn kv_store_skips_the_reserved_slot() {
        let mut d = FakeDevice::new();
        let qkv = d.alloc(2 * 13_568 * 2).unwrap();
        d.write_u16(qkv, &(0..2 * 13_568).map(|i| i as u16).collect::<Vec<_>>()).unwrap();
        let v = d.alloc(2 * 512 * 2).unwrap();
        let (kc, vc) = (d.alloc(256 * 768 * 2).unwrap(), d.alloc(256 * 512 * 2).unwrap());
        let idx = d.alloc(16).unwrap();
        d.write(idx, &[0i64, 129].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        d.call(Entry::KvStore, &mut Frame::new(kv_store_args(qkv, 2, 4, v, kc, vc, 256, idx))).unwrap();
        assert_eq!(d.read_u16(kc, 1).unwrap(), vec![0xa5a5], "slot 0 untouched");
        assert_eq!(d.read_u16(kc + 129 * 768 * 2, 2).unwrap(), vec![(13_568 + 12_288) as u16, (13_568 + 12_289) as u16]);
    }

    #[test]
    fn rope_scale_store_writes_q_k_and_the_scaled_v_and_skips_slot_zero() {
        use super::super::backend::rope_scale_store_args;
        let mut d = FakeDevice::new();
        // Two tokens of a full-attention layer: 64 query heads, 4 KV heads, head dims 192 / 128.
        let (qw, kw, vw) = (64 * 192, 4 * 192, 4 * 128);
        let width = qw + kw + vw;
        let qkv = d.alloc(2 * width * 2).unwrap();
        let vals: Vec<u16> = (0..2 * width).map(|i| f32_to_bf16(1.0 + (i % 7) as f32)).collect();
        d.write_u16(qkv, &vals).unwrap();
        let q = d.alloc(2 * qw * 2).unwrap();
        let (kc, vc) = (d.alloc(256 * kw * 2).unwrap(), d.alloc(256 * vw * 2).unwrap());
        let table = d.alloc(16 * 64 * 2).unwrap();
        let (pos, loc) = (d.alloc(16).unwrap(), d.alloc(16).unwrap());
        d.write(pos, &[3i64, 4].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        d.write(loc, &[0i64, 130].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let args = || rope_scale_store_args(qkv, 2, 4, q, kc, vc, 256, table, 16, pos, loc);
        d.call(Entry::RopeScaleStore, &mut Frame::new(args())).unwrap();
        assert_eq!(d.read_u16(q, qw).unwrap(), vals[..qw].to_vec());
        assert_eq!(d.read_u16(q + (qw * 2) as u64, qw).unwrap(), vals[width..width + qw].to_vec());
        assert_eq!(d.read_u16(kc, 1).unwrap(), vec![0xa5a5], "slot 0 untouched");
        assert_eq!(d.read_u16(kc + 130 * kw as u64 * 2, kw).unwrap(), vals[width + qw..width + qw + kw].to_vec());
        let v: Vec<u16> = vals[width + qw + kw..2 * width].iter().map(|&x| f32_to_bf16(bf16_to_f32(x) * V_SCALE_F32)).collect();
        assert_eq!(d.read_u16(vc + 130 * vw as u64 * 2, vw).unwrap(), v);
        // A position past the table, a location past the cache, a q of the wrong width: refused.
        d.write(pos, &[3i64, 16].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        assert!(d.call(Entry::RopeScaleStore, &mut Frame::new(args())).is_err());
        d.write(pos, &[3i64, 4].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        d.write(loc, &[0i64, 256].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        assert!(d.call(Entry::RopeScaleStore, &mut Frame::new(args())).is_err());
        d.write(loc, &[0i64, 130].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let mut bad = args();
        bad[1] = Arg::Tensor(TensorArg::contiguous(q, Dt::Bf16, &[2, qw as i64 - 192]));
        assert!(d.call(Entry::RopeScaleStore, &mut Frame::new(bad)).is_err());
        d.call(Entry::RopeScaleStore, &mut Frame::new(args())).unwrap();
    }

    #[test]
    fn v_scale_host_matches_the_f32_constant_on_finite_values() {
        // The f32 constant is 0x3F34FDF4; the bf16-rounded scale (0.70703125) gives the same result on every
        // finite bf16 input (the CPU sweep of the inventory), so only the source decides the constant.
        assert_eq!(V_SCALE_F32.to_bits(), 0x3f34_fdf4);
        for x in 0..=u16::MAX {
            let f = bf16_to_f32(x);
            if f.is_finite() {
                assert_eq!(v_scale_host(x), f32_to_bf16(f * 0.707f32), "{x:#06x}");
                assert_eq!(v_scale_host(x), f32_to_bf16(f * f32::from_bits(0x3f35_0000)), "{x:#06x}");
            }
        }
        assert_eq!(v_scale_host(0x7fc1), 0x7fff);
    }

    fn put_f32(dev: &mut FakeDevice, v: &[f32]) -> DevPtr {
        let p = dev.alloc(v.len() * 4).unwrap();
        dev.upload(p, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        p
    }

    fn get_f32(dev: &mut FakeDevice, p: DevPtr, n: usize) -> Vec<f32> {
        let mut b = vec![0u8; n * 4];
        dev.download(p, &mut b).unwrap();
        b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    fn get_i64(dev: &mut FakeDevice, p: DevPtr, n: usize) -> Vec<i64> {
        let mut b = vec![0u8; n * 8];
        dev.download(p, &mut b).unwrap();
        b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
    }

    /// The stand-ins of the shim's MTP and sampling entries: refused without the symmetric device or on no
    /// rows; the draft top1 and the argmax take the first of equal maxima; the softmax divides by the row's
    /// temperature; the renormalizations keep the top k (all for k <= 0) and the top-p prefix.
    #[test]
    fn the_mtp_shim_stand_ins_follow_the_torch_ops() {
        use crate::mimo::sampler::host_softmax;
        let mut dev = FakeDevice::new();
        let rows = [[1.0f32, 3.0, 3.0, -1.0], [0.5, f32::NEG_INFINITY, 2.0, 1.0]];
        let lp = put_f32(&mut dev, &rows.concat());
        let (probs, p, idx) = (dev.alloc(32).unwrap(), dev.alloc(8).unwrap(), dev.alloc(16).unwrap());
        assert!(dev.draft_top1(lp, 2, 4, probs, p, idx).is_err());
        assert!(dev.argmax_f32(lp, 2, 4, idx).is_err());
        dev.symmetric = true;
        assert!(dev.draft_top1(lp, 0, 4, probs, p, idx).is_err());
        dev.draft_top1(lp, 2, 4, probs, p, idx).unwrap();
        let pr = get_f32(&mut dev, probs, 8);
        for (r, row) in rows.iter().enumerate() {
            assert_eq!(pr[r * 4..r * 4 + 4], host_softmax(row, 1.0)[..]);
        }
        assert_eq!(get_i64(&mut dev, idx, 2), vec![1, 2]);
        assert_eq!(get_f32(&mut dev, p, 2), vec![pr[1], pr[6]]);
        let idx2 = dev.alloc(16).unwrap();
        dev.argmax_f32(lp, 2, 4, idx2).unwrap();
        assert_eq!(get_i64(&mut dev, idx2, 2), vec![1, 2]);
        let tp = put_f32(&mut dev, &[0.5, 2.0]);
        let out = dev.alloc(32).unwrap();
        dev.temperature_softmax(lp, tp, 2, 4, out).unwrap();
        let sm = get_f32(&mut dev, out, 8);
        assert_eq!(sm[..4], host_softmax(&rows[0], 0.5)[..]);
        assert_eq!(sm[4..], host_softmax(&rows[1], 2.0)[..]);
        // top_k 1 on [0.1, 0.6, 0.3, 0.0]: only 0.6 stays; top_k 0 keeps the row.
        let q = put_f32(&mut dev, &[0.1, 0.6, 0.3, 0.0, 0.25, 0.25, 0.25, 0.25]);
        let ks = dev.alloc(8).unwrap();
        dev.upload(ks, &[1i32, 0].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let ko = dev.alloc(32).unwrap();
        dev.top_k_renorm(q, 2, 4, ks, ko).unwrap();
        assert_eq!(get_f32(&mut dev, ko, 8), vec![0.0, 1.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25]);
        // top_p 0.8 keeps 0.6 and 0.3 (mass 0.9); top_p 1.0 keeps all.
        let ps = put_f32(&mut dev, &[0.8, 1.0]);
        let po = dev.alloc(32).unwrap();
        dev.top_p_renorm(q, 2, 4, ps, po).unwrap();
        let y = get_f32(&mut dev, po, 8);
        assert_eq!((y[0], y[3]), (0.0, 0.0));
        assert!((y[1] - 0.6 / 0.9).abs() < 1e-6 && (y[2] - 0.3 / 0.9).abs() < 1e-6);
        assert_eq!(y[4..], [0.25, 0.25, 0.25, 0.25]);
        // bf16 to f32 widening is exact.
        let b = dev.alloc(6).unwrap();
        dev.upload(b, &[0x3f80u16, 0xc000, 0x7f80].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let w = dev.alloc(12).unwrap();
        dev.widen_bf16(b, w, 3).unwrap();
        assert_eq!(get_f32(&mut dev, w, 3), vec![1.0, -2.0, f32::INFINITY]);
    }

    fn put_i64(dev: &mut FakeDevice, v: &[i64]) -> DevPtr {
        let p = dev.alloc(v.len() * 8).unwrap();
        dev.upload(p, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        p
    }

    fn put_i32(dev: &mut FakeDevice, v: &[i32]) -> DevPtr {
        let p = dev.alloc(v.len() * 4).unwrap();
        dev.upload(p, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        p
    }

    fn get_i32(dev: &mut FakeDevice, p: DevPtr, n: usize) -> Vec<i32> {
        let mut b = vec![0u8; n * 4];
        dev.download(p, &mut b).unwrap();
        b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    /// The draft-extend prepare of 3 real requests on a graph of 8 (rows 12 of 128): the token rows take the
    /// sources (the int32 ids widened) and the rest are zeroed; the real requests take their sources, the padded
    /// ones seq_lens 1, num_accept_tokens -1 and their stale correct-draft counts, the requests past the graph
    /// only seq_lens 1; select_index = 4 i + count; the gathered counts are 8 x 4 on every rank; the real hidden
    /// rows are copied. As the competitor's kernel (multi_layer_eagle.py, fill_draft_extend_prepare_buffers_kernel).
    #[test]
    fn the_draft_prepare_writes_what_the_competitors_kernel_writes() {
        let mut dev = FakeDevice::new();
        let (n, raw, bs, max_bs, max_tok, hid) = (12usize, 3usize, 8usize, 32usize, 128usize, 16usize);
        let mut tf = FillLaunch {
            input_ids: put_i64(&mut dev, &[7; 128]),
            positions: put_i64(&mut dev, &[7; 128]),
            out_cache_loc: put_i64(&mut dev, &[7; 128]),
            src_input_ids: put_i32(&mut dev, &(0..n as i32).map(|i| 100 + i).collect::<Vec<_>>()),
            src_positions: put_i64(&mut dev, &(0..n as i64).map(|i| 50 + i).collect::<Vec<_>>()),
            src_out_cache_loc: put_i64(&mut dev, &(0..n as i64).map(|i| 900 + i).collect::<Vec<_>>()),
            seq_lens: put_i32(&mut dev, &[9; 32]),
            req_pool_indices: put_i64(&mut dev, &[9; 32]),
            num_correct_drafts: put_i32(&mut dev, &(0..32).map(|i| i % 4).collect::<Vec<_>>()),
            num_accept_tokens: put_i32(&mut dev, &[9; 32]),
            select_index: put_i64(&mut dev, &[9; 32]),
            src_seq_lens: put_i64(&mut dev, &[54, 61, 70]),
            src_req_pool_indices: put_i64(&mut dev, &[5, 2, 11]),
            src_num_correct_drafts: put_i32(&mut dev, &[3, 0, 2]),
            src_num_accept_tokens: put_i32(&mut dev, &[4, 1, 3]),
            hidden_states: dev.alloc(max_tok * hid * 2).unwrap(),
            src_hidden_states: dev.alloc(n * hid * 2).unwrap(),
            global_num_tokens: put_i32(&mut dev, &[0; 8]),
            global_num_tokens_for_logprob: put_i32(&mut dev, &[0; 8]),
            num_tokens: n,
            max_num_token: max_tok,
            raw_bs: raw,
            bs,
            max_bs,
            num_tokens_per_bs: 4,
            num_front_tokens: 0,
            seq_len_fill_value: 1,
            hidden: hid,
            num_global: 8,
        };
        let h: Vec<u8> = (0..n * hid * 2).map(|i| (i % 253) as u8).collect();
        dev.upload(tf.src_hidden_states, &h).unwrap();
        assert_eq!(tf.variant().unwrap(), "tnrnbn");
        assert_eq!(tf.grid(), 1 + 32 + 1 + (n * hid).div_ceil(2048));
        dev.mtp_fill(&tf).unwrap();
        let ids = get_i64(&mut dev, tf.input_ids, max_tok);
        assert_eq!(ids[..n], (100..112).collect::<Vec<i64>>()[..]);
        assert!(ids[n..].iter().all(|&x| x == 0));
        let pos = get_i64(&mut dev, tf.positions, max_tok);
        assert_eq!((pos[0], pos[11], pos[12], pos[127]), (50, 61, 0, 0));
        let loc = get_i64(&mut dev, tf.out_cache_loc, max_tok);
        assert_eq!((loc[0], loc[11], loc[12]), (900, 911, 0));
        let sl = get_i32(&mut dev, tf.seq_lens, max_bs);
        assert_eq!(sl[..4], [54, 61, 70, 1]);
        assert!(sl[3..].iter().all(|&x| x == 1), "padded and past the graph: the fill value");
        let rpi = get_i64(&mut dev, tf.req_pool_indices, max_bs);
        assert_eq!(rpi[..4], [5, 2, 11, 9]);
        let ncd = get_i32(&mut dev, tf.num_correct_drafts, max_bs);
        assert_eq!(ncd[..8], [3, 0, 2, 3, 0, 1, 2, 3], "padded requests keep their stale counts");
        let nat = get_i32(&mut dev, tf.num_accept_tokens, max_bs);
        assert_eq!(nat[..9], [4, 1, 3, -1, -1, -1, -1, -1, 9]);
        let sel = get_i64(&mut dev, tf.select_index, max_bs);
        assert_eq!(sel[..9], [3, 4, 10, 15, 16, 21, 26, 31, 9]);
        assert_eq!(get_i32(&mut dev, tf.global_num_tokens, 8), vec![32; 8]);
        assert_eq!(get_i32(&mut dev, tf.global_num_tokens_for_logprob, 8), vec![32; 8]);
        let mut back = vec![0u8; n * hid * 2];
        dev.download(tf.hidden_states, &mut back).unwrap();
        assert_eq!(back, h);
        // Launches the cubins were not built for, and a prepare inside a capture, are refused.
        tf.max_bs = 16;
        assert!(dev.mtp_fill(&tf).is_err());
        tf.max_bs = 32;
        tf.num_tokens = 11;
        assert!(tf.variant().is_err());
        tf.num_tokens = 12;
        dev.begin_capture().unwrap();
        assert!(dev.mtp_fill(&tf).unwrap_err().to_string().contains("inside the graph capture"));
    }

    /// The prepare variants the engine launches (a rank's 1..bs requests on any graph key bs) are the nine the
    /// kit holds, by Triton's classes of (num_tokens, raw_bs, bs).
    #[test]
    fn the_engine_launches_nine_prepare_variants() {
        let mut names = std::collections::BTreeSet::new();
        for bs in crate::mimo::device::s5::GRAPH_KEYS {
            for raw in 1..=bs {
                let f = FillLaunch {
                    input_ids: 0,
                    positions: 0,
                    out_cache_loc: 0,
                    src_input_ids: 0,
                    src_positions: 0,
                    src_out_cache_loc: 0,
                    seq_lens: 0,
                    req_pool_indices: 0,
                    num_correct_drafts: 0,
                    num_accept_tokens: 0,
                    select_index: 0,
                    src_seq_lens: 0,
                    src_req_pool_indices: 0,
                    src_num_correct_drafts: 0,
                    src_num_accept_tokens: 0,
                    hidden_states: 0,
                    src_hidden_states: 0,
                    global_num_tokens: 0,
                    global_num_tokens_for_logprob: 0,
                    num_tokens: 4 * raw,
                    max_num_token: 128,
                    raw_bs: raw,
                    bs,
                    max_bs: 32,
                    num_tokens_per_bs: 4,
                    num_front_tokens: 0,
                    seq_len_fill_value: 1,
                    hidden: 4096,
                    num_global: 8,
                };
                names.insert(f.variant().unwrap());
            }
        }
        let want = ["tdrdbd", "tdrdbn", "tdrnbd", "tdrnbn", "tnr1b1", "tnr1bd", "tnr1bn", "tnrnbd", "tnrnbn"];
        assert_eq!(names.into_iter().collect::<Vec<_>>(), want);
        assert_eq!([0, 1, 4, 15, 16, 17, 32, 48].map(triton_class), ['d', '1', 'n', 'n', 'd', 'n', 'd', 'd']);
    }

    /// The rotation moves each request's ids one row left (its last row keeps its id) and writes the request's
    /// draft at its selected row, as `rotate_input_ids` with a `select_index`.
    #[test]
    fn the_draft_rotation_shifts_left_and_writes_the_draft_at_the_selected_row() {
        let mut dev = FakeDevice::new();
        let r = RotateLaunch {
            input_ids: put_i64(&mut dev, &[10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33]),
            extend_start_loc: put_i32(&mut dev, &[0, 4, 8]),
            extend_seq_lens: put_i32(&mut dev, &[4, 4, 4]),
            topk_index: put_i64(&mut dev, &[99, 98, 97]),
            select_index: put_i64(&mut dev, &[1, 7, 8]),
            bs: 3,
        };
        dev.mtp_rotate(&r).unwrap();
        assert_eq!(get_i64(&mut dev, r.input_ids, 12), vec![11, 99, 13, 13, 21, 22, 23, 98, 97, 32, 33, 33]);
    }

    /// The draft graph's torch ops: the embedding of clamped device ids and the draft token at the selected
    /// rows; inside a capture only with the torch capture pool open, which must be closed before the capture
    /// ends; a replay runs them on the current inputs.
    #[test]
    fn the_draft_graphs_torch_ops_capture_only_inside_the_torch_pool() {
        use crate::mimo::layer0::HIDDEN;
        use crate::mimo::sampler::host_softmax;
        let mut dev = FakeDevice::new();
        let vocab = 6;
        let table: Vec<u8> = (0..vocab * HIDDEN * 2).map(|i| (i / (HIDDEN * 2) * 16 + i % 7) as u8).collect();
        let t = dev.alloc(table.len()).unwrap();
        dev.upload(t, &table).unwrap();
        let ids = put_i64(&mut dev, &[2, -3, 9, 5]);
        let (cl, emb) = (dev.alloc(32).unwrap(), dev.alloc(4 * HIDDEN * 2).unwrap());
        assert!(dev.embed_rows(t, vocab, ids, 4, cl, emb).is_err(), "an S4 device only");
        dev.symmetric = true;
        dev.embed_rows(t, vocab, ids, 4, cl, emb).unwrap();
        assert_eq!(get_i64(&mut dev, cl, 4), vec![2, 0, 5, 5]);
        let mut e = vec![0u8; 4 * HIDDEN * 2];
        dev.download(emb, &mut e).unwrap();
        for (r, &tok) in [2usize, 0, 5, 5].iter().enumerate() {
            assert_eq!(e[r * HIDDEN * 2..(r + 1) * HIDDEN * 2], table[tok * HIDDEN * 2..(tok + 1) * HIDDEN * 2]);
        }
        let rows = [[1.0f32, 3.0, 0.0], [0.0, 0.0, 5.0], [2.0, 1.0, 0.0], [0.5, 0.25, 4.0]];
        let lg = put_f32(&mut dev, &rows.concat());
        let sel = put_i64(&mut dev, &[2, 1]);
        let (picked, probs, p, idx) = (dev.alloc(24).unwrap(), dev.alloc(24).unwrap(), dev.alloc(8).unwrap(), dev.alloc(16).unwrap());
        assert!(dev.draft_top1_rows(lg, 4, 3, sel, 5, picked, probs, p, idx).is_err(), "more requests than rows");
        dev.draft_top1_rows(lg, 4, 3, sel, 2, picked, probs, p, idx).unwrap();
        assert_eq!(get_f32(&mut dev, picked, 6), [rows[2], rows[1]].concat());
        assert_eq!(get_i64(&mut dev, idx, 2), vec![0, 2]);
        assert_eq!(get_f32(&mut dev, probs, 3), host_softmax(&rows[2], 1.0));
        // Captured: outside the pool refused; inside recorded and run on replay.
        assert!(dev.torch_capture_pool(true).is_err(), "no capture");
        dev.select_graph(7).unwrap();
        dev.begin_capture().unwrap();
        assert!(dev.draft_top1_rows(lg, 4, 3, sel, 2, picked, probs, p, idx).is_err());
        dev.torch_capture_pool(true).unwrap();
        assert!(dev.torch_capture_pool(true).is_err());
        dev.embed_rows(t, vocab, ids, 4, cl, emb).unwrap();
        dev.draft_top1_rows(lg, 4, 3, sel, 2, picked, probs, p, idx).unwrap();
        assert!(dev.end_capture().is_err(), "the pool is still open");
        dev.torch_capture_pool(false).unwrap();
        dev.end_capture().unwrap();
        assert_eq!(dev.graph_len(), 2);
        dev.upload(sel, &[0i64, 3].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        dev.replay().unwrap();
        assert_eq!(get_i64(&mut dev, idx, 2), vec![1, 2]);
        assert_eq!(dev.torch_pools, 1);
    }
}
