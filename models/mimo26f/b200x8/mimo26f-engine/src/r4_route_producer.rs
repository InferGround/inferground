//! One physical GPU record per attention owner; replies retire every reader.
#![allow(dead_code)]
use crate::{Error,Result};
use mimo26f_kernels::{set_device,DeviceBuf,Event,Stream};
use mimo26f_kernels::mimo26f::r4_device_record;
use std::sync::{Arc,Mutex};
use std::thread::{self,ThreadId};
pub(crate) type RecordLease=Arc<Mutex<DeviceBuf>>;

pub(crate) struct Producer {
    complete:Event,
    record:RecordLease,
    owner:u8,
    thread:ThreadId,
    poisoned:bool,
    launches:u64,
    frame_retirement:crate::r4_grouped_moe::return_frames::Retirement,
    host_profile:bool,stage_ns:u64,round_ns:u64,head_ns:u64,round_calls:u64,head_calls:u64,tail_ns:u64,tail_calls:u64,retire_ns:u64,retire_calls:u64,
}
impl Producer {
    pub(crate) fn new(owner:u8)->Result<Self> {
        if owner>=8||mimo26f_kernels::is_stub_build(){return Err(Error::new("r4-route-producer: fixed CUDA owner required"));}
        set_device(i32::from(owner))?;r4_device_record::cold_load()?;
        let record=Arc::new(Mutex::new(DeviceBuf::alloc(r4_device_record::RECORD_BYTES)?));
        let complete=Event::new_disable_timing()?;
        Ok(Self{frame_retirement:Default::default(),complete,record,owner,thread:thread::current().id(),poisoned:false,launches:0,host_profile:crate::r4_grouped_moe::expert_graphs::host_profile_requested()?,stage_ns:0,round_ns:0,head_ns:0,round_calls:0,head_calls:0,tail_ns:0,tail_calls:0,retire_ns:0,retire_calls:0})
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage(&mut self,stream:&Stream,h3:&DeviceBuf,ids:&DeviceBuf,weights:&DeviceBuf,
        epoch:u64,ordinal:u32,layer:u32)->Result<RecordLease> {
        let started=self.start_host_observation();
        let mut record=match self.record.lock(){Ok(r)=>r,Err(_)=>{eprintln!("r4-route-producer: record ownership poisoned; abort with source owners live");std::process::abort();}};
        let previous_failure=self.poisoned;self.poisoned=true;
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||->Result<()> {
            if previous_failure||self.thread!=thread::current().id(){return Err(Error::new("r4-route-producer: failed or foreign actor"));}
            set_device(i32::from(self.owner))?;
            if !record.owns_device_storage()||record.device()!=i32::from(self.owner)||record.bytes()!=r4_device_record::RECORD_BYTES {
                return Err(Error::new("r4-route-producer: physical record identity changed"));
            }
            // All three source borrows and the real output owner remain in this
            // stack until the final producer fence, including Err and panic.
            unsafe{r4_device_record::pack(stream,h3,ids,weights,&mut record,epoch,ordinal,layer)}?;Ok(())
        })).unwrap_or_else(|_|Err(Error::new("r4-route-producer: raw pack panicked")));
        if let Err(failure)=set_device(i32::from(self.owner)).and_then(|_|self.complete.record(stream)).and_then(|_|self.complete.sync()) {
            eprintln!("r4-route-producer: final producer drain failed: {failure}; abort with all borrows live");std::process::abort();
        }
        result?;self.poisoned=false;self.launches+=1;drop(record);
        self.stage_ns=self.stage_ns.saturating_add(crate::r4_grouped_moe::expert_graphs::elapsed_ns(started));
        // The coordinator receives real allocation ownership. It keeps this
        // clone until all P2P readers have completed, then returns the reply.
        Ok(Arc::clone(&self.record))
    }
    pub(crate) fn observe_return_frame_after_drop(&mut self,snapshot:mimo26f_kernels::host::ReturnFrameMetrics)->Result<()> {
        self.frame_retirement.observe_after_drop(self.owner,snapshot)
    }
    pub(crate) fn return_frame_retirement_metrics(&self)->serde_json::Value {self.frame_retirement.json()}
    pub(crate) fn launches(&self)->u64 {self.launches}
    pub(crate) fn start_host_observation(&self)->Option<std::time::Instant> {
        self.host_profile.then(std::time::Instant::now)
    }
    pub(crate) fn observe_round(&mut self,start:Option<std::time::Instant>) {
        if self.host_profile {self.round_calls+=1;self.round_ns=self.round_ns.saturating_add(crate::r4_grouped_moe::expert_graphs::elapsed_ns(start));}
    }
    pub(crate) fn observe_head(&mut self,start:Option<std::time::Instant>) {
        if self.host_profile {self.head_calls+=1;self.head_ns=self.head_ns.saturating_add(crate::r4_grouped_moe::expert_graphs::elapsed_ns(start));}
    }
    pub(crate) fn observe_sparse_tail(&mut self,start:Option<std::time::Instant>){
        if self.host_profile{self.tail_calls+=1;self.tail_ns=self.tail_ns.saturating_add(crate::r4_grouped_moe::expert_graphs::elapsed_ns(start));}
    }
    pub(crate) fn observe_output_retirement(&mut self,start:Option<std::time::Instant>){
        if self.host_profile&&start.is_some(){self.retire_calls+=1;self.retire_ns=self.retire_ns.saturating_add(crate::r4_grouped_moe::expert_graphs::elapsed_ns(start));}
    }
    pub(crate) fn host_metrics(&self)->Option<serde_json::Value> {
        self.host_profile.then(||serde_json::json!({"enabled":true,"owner":self.owner,
            "producer_calls":self.launches,"producer_stage_wall_ns":self.stage_ns,
            "dp8_round_calls":self.round_calls,"dp8_round_wall_ns":self.round_ns,
            "decode_head_calls":self.head_calls,"decode_head_wall_ns":self.head_ns,
            "sparse_tail_calls":self.tail_calls,"sparse_tail_wall_ns":self.tail_ns,
            "sparse_tail_scope":"Original shared expert submission; returned output remains owned",
            "owned_output_retire_calls":self.retire_calls,"owned_output_retire_wall_ns":self.retire_ns,
            "owned_output_retire_scope":"Original final y retirement after the MLP residual and observations",
            "gpu_api_calls_added":0,"wall_time_includes_gpu_and_peer_wait":true,
            "producer_scope":"Includes upstream attention and router work already queued before pack",
            "round_scope":"Includes peer readiness, transport, expert work and ordered return",
            "head_scope":"Includes original allocations, submission and retirement; decode only",
            "performance_eligible":false}))
    }

}
impl Drop for Producer {
    fn drop(&mut self) {
        if set_device(i32::from(self.owner)).and_then(|_|self.complete.sync()).is_err() {
            eprintln!("r4-route-producer: producer retirement failed with physical record live");std::process::abort();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn fixed_record_owner_can_follow_the_existing_rank_worker_factory() {
        fn assert_send<T:Send>(){}
        assert_send::<super::Producer>();assert_send::<super::RecordLease>();
        assert_eq!(mimo26f_kernels::mimo26f::r4_device_record::RECORD_BYTES,crate::r4_device_protocol::H3_BYTES+crate::r4_device_protocol::HEADER_BYTES);
    }
}
