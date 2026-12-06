//! Real Torch graph probe using the three already-captured native mHC operands.

use super::{d41f_mega_mhc_bridge, d41f_mega_mhc_ffn, finite, logical_sf, output_buffers, shape_kind, Buffer, INPUTS};
use ds41f_sys::abi::{status, Tensor};
use serde_json::{json, Value};
use std::{ffi::c_void, marker::PhantomData, rc::Rc};

const WARM_BEGIN: i32 = 1;
const WARM_END: i32 = 2;
const CAPTURE_BEGIN: i32 = 3;
const CAPTURE_END: i32 = 4;
const INSTANTIATE: i32 = 5;
const REPLAY: i32 = 6;
const PRESSURE: i32 = 7;
const INFO: i32 = 8;
const DESTROY: i32 = 9;
const ABORT: i32 = 10;
const REPLAYS: u64 = 16;

#[derive(Default)]
#[repr(C)]
struct GraphInfo { pool_first: u64, pool_second: u64, nodes: u64, replays: u64, captured_calls: u64 }

extern "C" {
    fn d41f_torch_graph_probe_create(device: i32, stream: *mut c_void, id: *mut u64) -> i32;
    fn d41f_torch_graph_probe_control(id: u64, stream: *mut c_void, op: i32, info: *mut GraphInfo) -> i32;
}

fn check(code: i32, phase: &str) -> Result<(), String> {
    if code == status::OK { Ok(()) }
    else { Err(format!("Graph operator probe {phase}: {code}: {}", crate::layer0::last_error())) }
}

struct Owner {
    id: u64,
    stream: *mut c_void,
    _thread_local: PhantomData<Rc<()>>,
}

impl Owner {
    fn new(device: i32, stream: *mut c_void) -> Result<Self, String> {
        let mut id = 0;
        // SAFETY: stream is live on this thread and CUDA device; id is a valid output.
        check(unsafe { d41f_torch_graph_probe_create(device, stream, &mut id) }, "create")?;
        if id == 0 { return Err("Graph owner returned a reserved ID".into()); }
        Ok(Self { id, stream, _thread_local: PhantomData })
    }

    fn op(&self, op: i32) -> Result<(), String> {
        // SAFETY: the non-Send owner retains the live stream and token through the call.
        check(unsafe { d41f_torch_graph_probe_control(self.id, self.stream, op, std::ptr::null_mut()) }, &format!("op {op}"))
    }

    fn info(&self) -> Result<GraphInfo, String> {
        let mut info = GraphInfo::default();
        // SAFETY: info points to a live ABI layout and the owner is still valid.
        check(unsafe { d41f_torch_graph_probe_control(self.id, self.stream, INFO, &mut info) }, "info")?;
        Ok(info)
    }

    fn finish(&mut self) -> Result<(), String> {
        self.op(DESTROY)?;
        // SAFETY: the dead token is expected to be rejected before CUDA access.
        let rejected = unsafe { d41f_torch_graph_probe_control(self.id, self.stream, REPLAY, std::ptr::null_mut()) };
        self.id = 0;
        if rejected != status::ERR_INVALID { return Err("Destroyed graph owner was not refused".into()); }
        Ok(())
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        if self.id != 0 {
            // SAFETY: the borrowed buffers and stream are still alive. Failed
            // probe work is not resumed in this process after best-effort abort.
            let _ = unsafe { d41f_torch_graph_probe_control(self.id, self.stream, ABORT, std::ptr::null_mut()) };
        }
    }
}

pub(super) struct Case {
    pub scope: String,
    pub column: bool,
    pub scalars: (f32, f32, i32),
    pub inputs: Vec<Vec<u8>>,
    pub outputs: Vec<Vec<u8>>,
    pub roles: Vec<&'static str>,
}

struct Io { inputs: Vec<Buffer>, outputs: Vec<Buffer>, descriptors: Vec<Tensor> }

fn call(case: &Case, io: &mut Io, stream: *mut c_void) -> Result<(), String> {
    let in_ptrs: Vec<_> = io.inputs.iter().map(Buffer::ptr).collect();
    let out_ptrs: Vec<_> = io.descriptors.iter_mut().map(|t| t as *mut Tensor).collect();
    let (hc, norm, block) = case.scalars;
    // SAFETY: the input/output storage and exact descriptor arrays stay live
    // across warm, capture, replay and the final synchronization.
    let rc = unsafe {
        if case.column { d41f_mega_mhc_bridge(in_ptrs.as_ptr(), 9, out_ptrs.as_ptr(), 7, hc, norm, block, stream) }
        else { d41f_mega_mhc_ffn(in_ptrs.as_ptr(), 9, out_ptrs.as_ptr(), 8, hc, norm, block, stream) }
    };
    check(rc, &case.scope)
}

fn sf_pitch(index: usize, column: bool) -> usize {
    if index == 7 { 128 } else if index == 6 && column { 4 } else { 1 }
}

fn verify(case: &Case, io: &Io) -> Result<usize, String> {
    let mut points = 0;
    for (i, (&role, expect)) in case.roles.iter().zip(&case.outputs).enumerate() {
        let raw = io.outputs[i].read()?;
        let pitch = sf_pitch(i, case.column);
        let actual = if i >= 6 {
            logical_sf(&raw, 1, 40, pitch, pitch != 1)?.into_iter().flat_map(u32::to_le_bytes).collect()
        } else { raw };
        let (shape, kind, _) = shape_kind(role)?;
        finite(kind, &actual, shape.iter().product())?;
        if actual != *expect { return Err(format!("Graph probe {} {role} did not reproduce captured bytes", case.scope)); }
        points += 1;
    }
    for (buf, want) in io.inputs.iter().zip(&case.inputs) {
        if buf.read_dense()? != *want { return Err("Graph probe modified an input".into()); }
    }
    Ok(points)
}

fn poison(case: &Case, io: &Io, byte: u8) -> Result<(), String> {
    for (i, expect) in case.outputs.iter().enumerate() {
        let data = io.descriptors[i].data.cast::<u8>();
        let pitch = sf_pitch(i, case.column);
        if pitch == 1 {
            crate::cudamem::memset(data.cast(), byte, expect.len())?;
        } else {
            for word in 0..40 {
                // SAFETY: each word is inside the full backing extent of output_buffers.
                let offset = unsafe { data.add(word * pitch * 4) };
                crate::cudamem::memset(offset.cast(), byte, 4)?;
            }
        }
    }
    Ok(())
}

fn fixture(device: i32, stream: *mut c_void, case: &Case, alternate: &Case, round: usize) -> Result<(Value, Io), String> {
    if case.scalars != alternate.scalars || case.roles != alternate.roles || case.column != alternate.column {
        return Err("Alternate probe operands are not interchangeable at the same addresses".into());
    }
    if !case.column && (case.inputs == alternate.inputs || case.outputs == alternate.outputs) {
        return Err("FFN alternation must replace both actual input and expected output bytes".into());
    }
    let inputs = INPUTS.iter().zip(&case.inputs).map(|(&name, raw)| {
        let (shape, kind, _) = shape_kind(name)?;
        Ok(Buffer::from_bytes(&shape, kind, raw))
    }).collect::<Result<Vec<_>, String>>()?;
    let (outputs, descriptors) = output_buffers(1, case.column);
    let mut io = Io { inputs, outputs, descriptors };
    let mut owner = Owner::new(device, stream)?;
    // SAFETY: wrong-stream and out-of-order operations are required to reject
    // before touching CUDA, and the token is still owned by this thread.
    let (wrong_stream, unwarmed) = unsafe {
        (d41f_torch_graph_probe_control(owner.id, std::ptr::null_mut(), WARM_BEGIN, std::ptr::null_mut()),
         d41f_torch_graph_probe_control(owner.id, stream, CAPTURE_BEGIN, std::ptr::null_mut()))
    };
    if wrong_stream != status::ERR_INVALID || unwarmed != status::ERR_INVALID { return Err("Graph probe state negatives failed".into()); }
    let token = owner.id;
    let foreign = std::thread::spawn(move || {
        // SAFETY: a token issued to another thread must be rejected before any
        // dereference or runtime call. The foreign caller supplies no pointer.
        unsafe { d41f_torch_graph_probe_control(token, std::ptr::null_mut(), REPLAY, std::ptr::null_mut()) }
    }).join().map_err(|_| "Graph probe foreign-owner check panicked")?;
    if foreign != status::ERR_INVALID { return Err("Foreign-thread graph owner was not refused".into()); }
    owner.op(WARM_BEGIN)?;
    call(case, &mut io, stream)?;
    owner.op(WARM_END)?;
    let eager_points = verify(case, &io)?;
    owner.op(CAPTURE_BEGIN)?;
    call(case, &mut io, stream)?;
    owner.op(CAPTURE_END)?;
    owner.op(INSTANTIATE)?;
    let mut replay_points = 0;
    for step in 0..REPLAYS {
        let expect = if step % 2 == 0 || step+1 == REPLAYS { case } else { alternate };
        for (input, raw) in io.inputs.iter_mut().zip(&expect.inputs) { input.upload(raw)?; }
        poison(expect, &io, if step % 2 == 0 { 0xa5 } else { 0x5a })?;
        if step == REPLAYS/2 { owner.op(PRESSURE)?; }
        owner.op(REPLAY)?;
        replay_points += verify(expect, &io)?;
    }
    let info = owner.info()?;
    if info.nodes == 0 || info.captured_calls != 1 || info.replays != REPLAYS || (info.pool_first, info.pool_second) == (0,0) {
        return Err("Graph probe has incomplete native graph evidence".into());
    }
    owner.finish()?;
    Ok((json!({"scope":case.scope,"round":round,"alternate_scope":alternate.scope,"graph_nodes":info.nodes,
        "pool":[info.pool_first,info.pool_second],"captured_calls":info.captured_calls,"replays":info.replays,
        "eager_points":eager_points,"exact_replay_points":replay_points,"input_bytes_verified_each_replay":true,
        "logical_output_poisoned":true,"torch_external_allocation_pressure":true,"destroyed_and_refused":true}), io))
}

pub(super) fn run(rank: usize, cases: &[Case]) -> Result<Value, String> {
    let ffn: Vec<_> = cases.iter().filter(|c| !c.column).collect();
    if cases.len() != 3 || ffn.len() != 2 || rank >= 8 { return Err("Missing fixed three actual graph probe operands".into()); }
    let device = rank as i32;
    let mut records = Vec::new();
    let mut retained_io = Vec::new();
    let mut pools = std::collections::BTreeSet::new();
    let first = crate::cudamem::install_forward_stream(device)?;
    let stream1 = ds41f_shim::stream::entry_or_refuse("mhc-torch-graph-probe");
    let mut round = |stream, number| -> Result<(), String> {
        for case in cases {
            let alternate = if case.column { case } else if case.scope == ffn[0].scope { ffn[1] } else { ffn[0] };
            let (row, io) = fixture(device, stream, case, alternate, number)?;
            let pool = row["pool"].to_string();
            if !pools.insert(pool) { return Err("Graph owner pool ID was reused".into()); }
            records.push(row);
            retained_io.push(io);
        }
        Ok(())
    };
    round(stream1, 0)?;
    let second = crate::cudamem::install_forward_stream(device)?;
    let stream2 = ds41f_shim::stream::entry_or_refuse("mhc-torch-graph-probe");
    if stream1.is_null() || stream2.is_null() || stream1 == stream2 { return Err("Graph probe needs two distinct real streams".into()); }
    round(stream2, 1)?;
    drop(second);
    drop(first);
    drop(retained_io);
    if records.len() != 6 || pools.len() != 6 { return Err("Graph probe did not complete all six owner lifetimes".into()); }
    Ok(json!({"state":"ACTUAL_N1_MHC_TORCH_GRAPH_PROBE_EXACT","rank":rank,"owner_lifetimes":6,"distinct_streams":2,
        "replays":6*REPLAYS,"records":records,"production_graph_admission_changed":false,"performance_qualification":false}))
}
