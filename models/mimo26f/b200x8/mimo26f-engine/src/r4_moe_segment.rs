//! Actual MoE graph ownership and replay, following the reviewed fixed-buffer contract.
use super::*;
use crate::r4_device_scope::{Buffer,Expected};
use mimo26f_kernels::r4_segment_graph::{Family,Layer};
use std::path::Path;
use std::sync::{Arc,Mutex};
const RESERVE:u64=16*1024*1024;

#[derive(Clone)]
struct Memory {base:[(u64,u64);8],minimum:[u64;8],steady:[u64;8],observations:u64}
impl Memory {
    fn new(base:[(u64,u64);8])->Result<Self>{
        if base.iter().any(|&(free,total)|free==0||free>total){return Err(Error::new("segment cold memory baseline is invalid"));}
        Ok(Self{base,minimum:base.map(|(free,_)|free),steady:base.map(|(free,_)|free),observations:0})
    }
    fn observe(&mut self,actual:[(u64,u64);8])->Result<()> {
        if std::env::var("IG_MIMO26F_R4_MOE_MEMORY_OBSERVATION").as_deref()==Ok("1") {
            eprintln!("R4_SEGMENT_MEMORY observation={} base_free={:?} actual_free={:?} previous_minimum={:?} reserve={RESERVE}",
                self.observations,self.base.map(|(free,_)|free),actual.map(|(free,_)|free),self.minimum);
        }
        for (owner,(free,total))in actual.into_iter().enumerate(){
            if total!=self.base[owner].1||free>self.base[owner].0{return Err(Error::new("segment cold physical memory isolation changed"));}
            self.minimum[owner]=self.minimum[owner].min(free);self.steady[owner]=free;
            if self.base[owner].0-self.minimum[owner]>RESERVE{return Err(Error::new(format!("segment graph cold peak exceeds original 16 MiB reserve on owner {owner}: observation={} peak={} current_delta={} base_free={} minimum_free={} actual_free={} total={total}",self.observations,self.base[owner].0-self.minimum[owner],self.base[owner].0-free,self.base[owner].0,self.minimum[owner],free)));}
        }
        self.observations+=1;Ok(())
    }
    fn line(&self)->String{
        let peak:Vec<_>=(0..8).map(|i|self.base[i].0-self.minimum[i]).collect();
        let steady:Vec<_>=(0..8).map(|i|self.base[i].0-self.steady[i]).collect();
        format!("r4_segment_graph_peak_device_bytes={peak:?} r4_segment_graph_steady_device_bytes={steady:?} r4_segment_graph_memory_observations={} r4_segment_graph_reserve_per_card={RESERVE}",self.observations).replace(", ",",")
    }
}
/// Drop order matters: actor-held source graphs and banks retire before round slots.
pub(crate) struct Resources {
    pub compute:OwnedExpertWorkers,
    pub transport:Option<DeviceRouteTransport>,
    pub round:Option<MoeShardDevice>,
    memory:Option<Memory>,
}
impl Resources {
    fn observe(&mut self)->Result<()> {
        let actual=self.compute.segment_physical_memory()?;
        self.memory.as_mut().ok_or_else(||Error::new("segment has no eight-device cold baseline"))?.observe(actual)
    }
}
pub(crate) struct Runtime {
    eager:Option<Resources>,family:Option<Family<Resources>>,poisoned:bool,
}
impl Runtime {
    pub(crate) fn new(compute:OwnedExpertWorkers)->Self{
        Self{eager:Some(Resources{compute,transport:None,round:None,memory:None}),family:None,poisoned:false}
    }
    pub(crate) fn idle(&mut self)->Result<&mut Resources>{
        if self.poisoned{return Err(Error::new("MoE segment runtime is permanently poisoned"));}
        if let Some(family)=self.family.as_mut(){
            // SAFETY: this runtime is accessed by one coordinator, with no async
            // root API. Stable round reset changes only the original CPU plan.
            return unsafe{family.idle_resources()}.map_err(Error::from);
        }
        self.eager.as_mut().ok_or_else(||Error::new("MoE segment physical resources are absent"))
    }
    fn prepare(&mut self,directory:&Path,rows:usize)->Result<()> {
        if self.family.is_some(){return Ok(());}
        self.poisoned=true;
        let mut resources=self.eager.take().ok_or_else(||Error::new("segment cold owners already consumed"))?;
        if resources.transport.is_some()||!matches!(rows,8|64){return Err(Error::new("segment cold transport identity refused"));}
        let round=resources.round.as_ref().ok_or_else(||Error::new("segment requires completed original matrix prefill"))?;
        if !round.peer_all||round.compare{return Err(Error::new("segment requires real enabled P2P and the original non-compare mode"));}
        // Sample every actual device before any new scope, transport, DLL,
        // stream or graph allocation can affect a different device's baseline.
        resources.memory=Some(Memory::new(resources.compute.segment_physical_memory()?)?);
        set_device(0)?;
        let global=Arc::new(Mutex::new(Buffer::new(0)?));
        let mut transport=DeviceRouteTransport::new(round,directory,rows)?;
        let coordinator=transport.capture_segment_sources(round,directory,global.clone())?;
        resources.transport=Some(transport);
        let snapshots=resources.compute.capture_moe_segment_sources(&mut resources.round.as_mut().expect("retained actual round").bufs,&global,rows)?;
        // Include the temporary peak of each original actor source capture, not
        // merely the final steady allocation count after cloning.
        let mut source_peak=resources.memory.as_ref().expect("installed baseline").base;
        for (owner,snapshot)in snapshots.iter().enumerate(){
            if snapshot.scope_cold_bytes>RESERVE{return Err(Error::new("local scope alone exceeds its original graph reserve"));}
            source_peak[owner].0=snapshot.capture_memory[1];
        }
        resources.memory.as_mut().expect("installed baseline").observe(source_peak)?;resources.observe()?;
        let layers:Vec<_>=(3..78).map(|layer|Layer{layer,children:std::array::from_fn(|index|match index{
            0=>coordinator[0],9=>coordinator[1],_=>snapshots[index-1].children[(layer-3)as usize].0,
        })}).collect();
        // SAFETY: the actual actor pool, fixed round slots, scope/module and
        // transport owners move together into Family. Source captures stay live
        // until every real parent has cloned and its upload actually drained.
        let mut family=unsafe{Family::new_reused_observed(resources,&layers,|owners|owners.observe().map_err(|failure|
            mimo26f_kernels::Error(Box::leak(failure.to_string().into_boxed_str()))))}?;
        let owners=unsafe{family.idle_resources()}?;
        owners.compute.release_moe_segment_sources()?;
        owners.transport.as_mut().expect("retained physical transport").release_segment_sources()?;owners.observe()?;
        self.family=Some(family);self.poisoned=false;Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(&mut self,directory:&Path,payloads:&mut DevicePayloadWorkers,inputs:&[(u8,crate::r4_route_producer::RecordLease)],
        epoch:u64,ordinal:u32,layer:u32)->Result<Vec<(u8,DeviceBuf)>> {
        let expected=Expected::new(epoch,ordinal,layer,inputs.len()*8)?;
        if self.poisoned{return Err(Error::new("MoE segment runtime is permanently poisoned"));}
        self.prepare(directory,inputs.len()*8)?;
        self.poisoned=true;
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||->Result<Vec<(u8,DeviceBuf)>>{
            let family=self.family.as_mut().ok_or_else(||Error::new("segment physical family disappeared"))?;
            let owners:Vec<_>=inputs.iter().map(|(owner,_)|*owner).collect();
            {
                let resources=unsafe{family.idle_resources()}?;
                let transport=resources.transport.as_ref().expect("retained transport");
                let round=resources.round.as_mut().expect("retained round");
                if round.poisoned||transport.rows()!=inputs.len()*8{return Err(Error::new("segment poisoned round or fixed row geometry changed"));}
                transport.check(round,&owners)?;round.poisoned=true;
                payloads.stage_records(&mut round.bufs,inputs,epoch,ordinal,layer)?;
                set_device(0)?;
                let shared=transport.scope()?;
                // Actual parent completion precedes this host metadata update.
                unsafe{shared.lock().map_err(|_|Error::new("segment scope source poisoned"))?.upload_after_actual_drain(expected)}?;
            }
            unsafe{family.run(expected.layer())}?;
            let resources=unsafe{family.idle_resources()}?;
            resources.compute.finish_moe_segment()?;
            set_device(0)?;resources.transport.as_ref().expect("retained transport").check_segment_status()?;
            let round=resources.round.as_mut().expect("retained round");
            let output=payloads.finish_records(&round.bufs,&owners)?;
            // Original finite/status and ordered FP64 combine publish gates all
            // finish before either the accepted leases or output owners return.
            round.poisoned=false;Ok(output)
        })).unwrap_or_else(|_|Err(Error::new("MoE segment coordinator panicked after acceptance")));
        // Family::run drains the actual root even on launch failure. Stage and
        // finish retain their original actor guards; no capture stream is used
        // as a substitute for this root's last reader.
        if result.is_ok(){self.poisoned=false;}else{payloads.poison();}result
    }
    pub(crate) fn witness(&mut self)->Result<String>{
        let replays=self.family.as_ref().map_or(0,Family::replays);
        let host=self.family.as_ref().map_or(0,Family::explicit_host_bytes);
        let executables=self.family.as_ref().map_or(0,Family::executable_count);
        let cold_updates=self.family.as_ref().map_or(0,Family::cold_updates);
        let hot_updates=self.family.as_ref().map_or(0,Family::hot_updates);
        let resources=self.idle()?;
        let memory=resources.memory.as_ref().ok_or_else(||Error::new("segment witness has no observed memory"))?;
        Ok(format!("{} r4_moe_segment_graph=1 r4_moe_segment_parents=75 r4_moe_segment_child_nodes=10 r4_moe_segment_edges=16 r4_moe_segment_replays={replays} r4_moe_segment_exec_mode=single_update r4_moe_segment_executables={executables} r4_moe_segment_cold_updates={cold_updates} r4_moe_segment_hot_updates={hot_updates} r4_moe_segment_explicit_host_bytes={host} r4_moe_segment_scope_requested_bytes=288 r4_moe_segment_production_qualified=0 {}",resources.compute.witness_line(),memory.line()))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cold_peak_covers_cross_device_cold_allocations_and_refuses_reserve_growth(){
        let base=[(64*1024*1024,128*1024*1024);8];let mut ledger=Memory::new(base).unwrap();
        let mut observed=base;observed[7].0-=RESERVE;ledger.observe(observed).unwrap();ledger.observe(base).unwrap();
        assert_eq!(ledger.base[7].0-ledger.minimum[7],RESERVE);
        observed[7].0-=1;assert!(ledger.observe(observed).is_err());
        let mut ledger=Memory::new(base).unwrap();observed=base;observed[0].1+=1;assert!(ledger.observe(observed).is_err());
        observed=base;observed[3].0+=1;assert!(ledger.observe(observed).is_err());assert!(Memory::new([(0,1);8]).is_err());
    }
}

#[cfg(all(test, mimo26f_internal))]
#[path="r4_moe_segment_device_tests.rs"]
mod device_tests;
