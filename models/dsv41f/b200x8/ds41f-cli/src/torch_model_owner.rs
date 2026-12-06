//! Model-private binding to the same-stream Torch graph owner.

use ds41f_sys::abi::status;
use serde_json::{json, Value};
use std::{ffi::c_void, marker::PhantomData, rc::Rc};

const WARM_BEGIN: i32 = 1;
const WARM_END: i32 = 2;
const CAPTURE_BEGIN: i32 = 3;
const CAPTURE_END: i32 = 4;
const INSTANTIATE: i32 = 5;
const REPLAY: i32 = 6;
const INFO: i32 = 8;
const DESTROY: i32 = 9;
const ABORT: i32 = 10;

#[repr(C)]
#[derive(Default)]
struct Info { pool_first: u64, pool_second: u64, nodes: u64, replays: u64, captured_calls: u64 }

#[cfg(feature = "cuda-mem")]
#[repr(C)]
#[derive(Default)]
pub(crate) struct GraphReplayTimes {
    pub(crate) owner_validation_ns: u64,
    pub(crate) device_and_stream_guard_ns: u64,
    pub(crate) torch_replay_ns: u64,
}

#[cfg(feature = "cuda-mem")]
#[repr(C)]
#[derive(Default)]
struct GraphTopology {
    nodes: u64,
    edges: u64,
    roots: u64,
    node_types: [u64; 32],
}

#[repr(C)]
#[derive(Default)]
struct GraphPrivatePool {
    pool_first: u64,
    pool_second: u64,
    segments: u64,
    reserved_bytes: u64,
}

extern "C" {
    fn d41f_torch_graph_model_private_pool(id: u64, stream: *mut c_void, pool: *mut GraphPrivatePool) -> i32;
    fn d41f_torch_graph_model_create(device: i32, stream: *mut c_void, id: *mut u64) -> i32;
    fn d41f_torch_graph_model_control(id: u64, stream: *mut c_void, op: i32, info: *mut Info) -> i32;
    #[cfg(feature = "cuda-mem")]
    fn d41f_torch_graph_model_replay_observed(id: u64, stream: *mut c_void, times: *mut GraphReplayTimes) -> i32;
    #[cfg(feature = "cuda-mem")]
    fn d41f_torch_graph_model_topology(id: u64, stream: *mut c_void, topology: *mut GraphTopology) -> i32;
}

fn checked(code: i32, action: &str) -> Result<(), String> {
    if code == status::OK { Ok(()) }
    else { Err(format!("Torch model graph {action}: {code}: {}", crate::layer0::last_error())) }
}

pub(crate) struct TorchModelOwner { id: u64, stream: *mut c_void, _thread: PhantomData<Rc<()>> }

impl TorchModelOwner {
    pub(crate) fn new(device: i32) -> Result<Self, String> {
        let stream = ds41f_shim::stream::current();
        if stream.is_null() { return Err("Torch model graph requires the installed forward stream".into()); }
        let mut id = 0;
        // SAFETY: the installed forward stream outlives this request and id is writable.
        checked(unsafe { d41f_torch_graph_model_create(device, stream, &mut id) }, "create")?;
        if id == 0 { return Err("Torch model graph returned a reserved owner ID".into()); }
        Ok(Self { id, stream, _thread: PhantomData })
    }
    pub(super) fn id(&self) -> u64 { self.id }
    pub(super) fn stream(&self) -> *mut c_void { self.stream }
    fn op(&self, op: i32, label: &str) -> Result<(), String> {
        // SAFETY: the owner is thread-local and its installed stream remains live.
        checked(unsafe { d41f_torch_graph_model_control(self.id,self.stream,op,std::ptr::null_mut()) }, label)
    }
    pub(crate) fn warm_begin(&self) -> Result<(), String> { self.op(WARM_BEGIN,"warm begin") }
    pub(crate) fn warm_end(&self) -> Result<(), String> { self.op(WARM_END,"warm end") }
    pub(super) fn capture_begin(&self) -> Result<(), String> { self.op(CAPTURE_BEGIN,"capture begin") }
    pub(super) fn capture_end(&self) -> Result<(), String> { self.op(CAPTURE_END,"capture end") }
    pub(super) fn instantiate(&self) -> Result<(), String> { self.op(INSTANTIATE,"instantiate") }
    pub(super) fn replay(&self) -> Result<(), String> { self.op(REPLAY,"replay launch") }
    #[cfg(feature = "cuda-mem")]
    pub(super) fn replay_observed(&self) -> Result<GraphReplayTimes, String> {
        let mut times = GraphReplayTimes::default();
        // SAFETY: this thread owns the graph and times is writable for the call.
        checked(unsafe { d41f_torch_graph_model_replay_observed(self.id, self.stream, &mut times) },
                "observed replay launch")?;
        Ok(times)
    }

    #[cfg(feature = "cuda-mem")]
    pub(super) fn topology(&self) -> Result<Value, String> {
        let mut info = GraphTopology::default();
        // SAFETY: this thread owns the live retained graph and info is writable.
        checked(unsafe { d41f_torch_graph_model_topology(self.id, self.stream, &mut info) },
                "topology")?;
        if info.nodes == 0 || info.roots == 0 || info.node_types.iter().sum::<u64>() != info.nodes {
            return Err("Torch model graph topology is incomplete".into());
        }
        let node_types = info.node_types.into_iter().enumerate()
            .filter(|(_, count)| *count > 0)
            .map(|(kind, count)| (kind.to_string(), json!(count)))
            .collect::<serde_json::Map<_, _>>();
        Ok(json!({"nodes": info.nodes, "edges": info.edges, "roots": info.roots,
                  "node_types_by_cuda_enum": node_types}))
    }

    pub(super) fn private_pool_receipt(&self) -> Result<Value, String> {
        let mut pool = GraphPrivatePool::default();
        // SAFETY: this thread owns the live graph and pool is writable.
        checked(
            unsafe { d41f_torch_graph_model_private_pool(self.id, self.stream, &mut pool) },
            "private CUDA pool snapshot",
        )?;
        if pool.pool_first == 0 || pool.pool_second != 0
            || (pool.segments == 0) != (pool.reserved_bytes == 0)
        {
            return Err("Torch model graph private CUDA pool snapshot is inconsistent".into());
        }
        Ok(json!({
            "pool": [pool.pool_first, pool.pool_second],
            "allocator": "native",
            "segments": pool.segments,
            "reserved_bytes": pool.reserved_bytes,
        }))
    }

    pub(super) fn info(&self) -> Result<(usize, Value), String> {
        let mut info = Info::default();
        // SAFETY: info is a live C ABI output and only this thread uses the owner.
        checked(unsafe { d41f_torch_graph_model_control(self.id,self.stream,INFO,&mut info) },"info")?;
        if info.nodes == 0 || info.captured_calls == 0 || (info.pool_first,info.pool_second)==(0,0) {
            return Err("Torch model graph has incomplete owner evidence".into());
        }
        let nodes = usize::try_from(info.nodes).map_err(|_| "Graph node count overflow")?;
        Ok((nodes,json!({"owner":"at::cuda::CUDAGraph","pool":[info.pool_first,info.pool_second],"nodes":nodes,
            "real_replays":info.replays,"native_mhc_calls":info.captured_calls,"same_primary_stream":true,"owner_id":self.id})))
    }
    pub(super) fn destroy(&mut self) -> Result<(), String> {
        self.op(DESTROY,"destroy")?;
        self.id=0;
        Ok(())
    }
}

impl Drop for TorchModelOwner {
    fn drop(&mut self) {
        if self.id != 0 {
            // The worker ends if the owner did not reach the normal close path.
            let _ = self.op(ABORT,"abort");
        }
    }
}
