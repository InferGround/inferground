//! Fixed original P2P transport, owned exclusively by the coordinator actor.
use super::*;
use crate::r4_device_ops::{RecordArrays,RecordKernel};
use crate::r4_route_producer::RecordLease;
use std::path::Path;

pub(crate) struct DeviceRouteTransport {
    // Original source graphs retire before every referenced physical allocation.
    segment_children:Option<[mimo26f_kernels::r4_segment_graph::Captured;2]>,
    segment_scope:Option<(crate::r4_device_scope::Kernel,crate::r4_device_scope::Shared)>,
    h3:DeviceBuf,headers:DeviceBuf,pointers:DeviceBuf,record:RecordArrays,kernel:RecordKernel,
    addresses:[u64;32],rows:usize,
    host_profile:bool,host_rounds:u64,host_ns:[u64;7],
}
impl DeviceRouteTransport {
    pub(crate) fn new(round:&MoeShardDevice,directory:&Path,rows:usize)->Result<Self> {
        set_device(0)?;
        let tables=round.device_route_cold_tables(rows)?;
        let mut h3=DeviceBuf::alloc(64*48)?;let mut headers=DeviceBuf::alloc(64*48)?;let mut pointers=DeviceBuf::alloc(256)?;
        h3.write(0,&crate::r4_device_protocol::ColdTables::segment_bytes(&tables.h3))?;
        headers.write(0,&crate::r4_device_protocol::ColdTables::segment_bytes(&tables.headers))?;
        let raw:Vec<_>=tables.pointers.iter().flat_map(|v|v.to_le_bytes()).collect();pointers.write(0,&raw)?;
        let record=RecordArrays::new()?;let kernel=RecordKernel::new(directory,0)?;
        let result=Self{segment_children:None,segment_scope:None,h3,headers,pointers,record,kernel,addresses:tables.pointers,rows,host_profile:crate::r4_grouped_moe::expert_graphs::host_profile_requested()?,host_rounds:0,host_ns:[0;7]};
        if result.bytes()!=9764{return Err(Error::new("fixed transport queried byte ledger changed"));}Ok(result)
    }
    pub(crate) fn bytes(&self)->usize {self.h3.bytes()+self.headers.bytes()+self.pointers.bytes()+self.record.bytes()}
    pub(super) fn rows(&self)->usize{self.rows}
    pub(super) fn scope(&self)->Result<crate::r4_device_scope::Shared>{
        self.segment_scope.as_ref().map(|(_,scope)|scope.clone()).ok_or_else(||Error::new("segment transport has no actual global scope"))
    }
    pub(super) fn capture_segment_sources(&mut self,round:&MoeShardDevice,directory:&Path,
        global:crate::r4_device_scope::Shared)->Result<[mimo26f_kernels::r4_segment_graph::Child;2]> {
        if self.segment_children.is_some()||self.segment_scope.is_some(){return Err(Error::new("segment transport can capture only once"));}
        set_device(0)?;let stream=Stream::per_thread();
        self.segment_scope=Some((crate::r4_device_scope::Kernel::new(directory,0,&stream)?,global));
        // SAFETY: Resources owns this transport, all real round slots, and the
        // actor pool until the physical parent stream completes and retires.
        let dispatch=unsafe{mimo26f_kernels::r4_segment_graph::Captured::on(&stream,||{
            mimo26f_kernels::r4_parallel_copy::copy_fixed_device_descriptors(&self.h3,&self.pointers)?;
            mimo26f_kernels::r4_parallel_copy::copy_fixed_device_descriptors(&self.headers,&self.pointers)
        })}?;
        let returned=unsafe{mimo26f_kernels::r4_segment_graph::Captured::on(&stream,||{
            let (kernel,shared)=self.segment_scope.as_ref().ok_or(mimo26f_kernels::Error("transport scope disappeared"))?;
            let scope=shared.lock().map_err(|_|mimo26f_kernels::Error("global scope mutex poisoned"))?;
            kernel.enqueue(&stream,&round.bufs[0].recv,&scope,&mut self.record)
                .map_err(|failure|mimo26f_kernels::Error(Box::leak(failure.to_string().into_boxed_str())))?;
            mimo26f_kernels::mimo26f::r4_device_record::check_scope(stream.as_raw(),&self.record.masks,&mut self.record.status,self.rows)?;
            mimo26f_kernels::r4_parallel_copy::copy_fixed_device_descriptors(&self.record.segments,&self.pointers)
        })}?;
        if dispatch.topology()?!=[2,2,0,0]||returned.topology()?!=[3,3,0,0]{
            return Err(Error::new("actual coordinator child lost its original copy or status kernel topology"));
        }
        let children=[dispatch.borrowed_child(),returned.borrowed_child()];
        self.segment_children=Some([dispatch,returned]);Ok(children)
    }
    pub(super) fn release_segment_sources(&mut self)->Result<()> {
        if self.segment_children.is_none(){return Err(Error::new("transport segment source graphs are absent"));}
        drop(self.segment_children.take());Ok(())
    }
    pub(super) fn check_segment_status(&self)->Result<()> {
        let mut raw=[0;4];self.record.status.read(0,&mut raw)?;
        let status=i32::from_le_bytes(raw);
        if status!=0{return Err(Error::new(format!("segment GPU0 original header rejected before publish: {status}")));}Ok(())
    }
    fn host_start(&self)->Option<std::time::Instant>{self.host_profile.then(std::time::Instant::now)}
    fn observe(&mut self,index:usize,start:Option<std::time::Instant>){
        if self.host_profile{self.host_ns[index]=self.host_ns[index].saturating_add(crate::r4_grouped_moe::expert_graphs::elapsed_ns(start));}
    }
    pub(crate) fn host_phase_line(&self)->Option<String>{self.host_profile.then(||format!(
        "r4_coord_rounds={} r4_coord_stage_wall_ns={} r4_coord_dispatch_wall_ns={} r4_coord_experts_wall_ns={} r4_coord_return_wall_ns={} r4_coord_finish_wall_ns={} r4_coord_final_fence_wall_ns={} r4_coord_total_wall_ns={} r4_coord_gpu_api_calls_added=0 r4_coord_includes_actor_gpu_wait=1",
        self.host_rounds,self.host_ns[0],self.host_ns[1],self.host_ns[2],self.host_ns[3],self.host_ns[4],self.host_ns[5],self.host_ns[6]))}
    pub(super) fn check(&self,round:&MoeShardDevice,owners:&[u8])->Result<()> {
        let expected=if self.rows==8{vec![0]}else{(0..8).collect()};
        if owners!=expected||round.bufs.len()!=8||round.compare||!round.peer_all {
            return Err(Error::new("fixed transport owner set, compare mode or peer access refused"));
        }
        for (card,slot) in round.bufs.iter().enumerate() {
            for (index,buffer) in [&slot.hidden,&slot.recv,&slot.oh,&slot.comb].iter().enumerate() {
                if buffer.ptr() as u64!=self.addresses[card*4+index]||buffer.device()!=card as i32 {
                    return Err(Error::new("fixed transport physical slots moved after cold binding"));
                }
            }
        }Ok(())
    }
}
impl MoeShardDevice {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_fixed_records(&mut self,transport:&mut DeviceRouteTransport,compute:&mut OwnedExpertWorkers,
        payloads:&mut DevicePayloadWorkers,inputs:&[(u8,RecordLease)],epoch:u64,ordinal:u32,layer:u32)->Result<Vec<(u8,DeviceBuf)>> {
        if self.poisoned{return Err(Error::new("fixed transport round poisoned"));}
        let owners:Vec<_>=inputs.iter().map(|(owner,_)|*owner).collect();transport.check(self,&owners)?;
        self.poisoned=true;
        let total_start=transport.host_start();if transport.host_profile{transport.host_rounds+=1;}
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||->Result<Vec<(u8,DeviceBuf)>> {
            let stage_start=transport.host_start();
            payloads.stage_records(&mut self.bufs,inputs,epoch,ordinal,layer)?;transport.observe(0,stage_start);
            let dispatch_start=transport.host_start();
            set_device(0)?;clear_latched("fixed record symmetric dispatch boundary")?;
            // SAFETY: cold tables cover all real peer spans. Every source owner
            // remains borrowed through all actor replies and the final PTDS fence.
            unsafe {
                mimo26f_kernels::r4_parallel_copy::copy_fixed_device_descriptors(&transport.h3,&transport.pointers)?;
                mimo26f_kernels::r4_parallel_copy::copy_fixed_device_descriptors(&transport.headers,&transport.pointers)?;
            }
            self.fence_sym_launch()?;transport.observe(1,dispatch_start);
            let experts_start=transport.host_start();
            compute.compute_fixed_records(epoch,ordinal,layer,transport.rows,&mut self.bufs)?;transport.observe(2,experts_start);
            let return_start=transport.host_start();
            set_device(0)?;
            unsafe {
                transport.kernel.prepare(Stream::per_thread().as_raw(),&self.bufs[0].recv,epoch,ordinal,layer,transport.rows,&mut transport.record)?;
                mimo26f_kernels::r4_parallel_copy::copy_fixed_device_descriptors(&transport.record.segments,&transport.pointers)?;
            }
            self.fence_sym_launch()?;
            let mut raw=[0u8;4];transport.record.status.read(0,&mut raw)?;
            let status=i32::from_le_bytes(raw);
            if status!=0{return Err(Error::new(format!("fixed GPU0 header rejected before publish: {status}")));}
            transport.observe(3,return_start);let finish_start=transport.host_start();
            let outputs=payloads.finish_records(&self.bufs,&owners);transport.observe(4,finish_start);outputs
        })).unwrap_or_else(|_|Err(Error::new("fixed record transport panicked")));
        let final_start=transport.host_start();
        if let Err(failure)=set_device(0).map_err(Error::from).and_then(|_|self.fence_sym_launch()) {
            eprintln!("fixed record transport: final GPU0 fence failed: {failure}; abort with all physical owners live");std::process::abort();
        }
        transport.observe(5,final_start);transport.observe(6,total_start);
        if result.is_ok(){self.poisoned=false;}else{payloads.poison();}result
    }
}

impl DeviceRouteTransport {
    /// Allocate on worker zero before core graph memory baselines; bind once after prefill.
    pub(crate) fn new_local_cold(directory:&Path)->Result<Self>{
        if mimo26f_kernels::is_stub_build()||mimo26f_kernels::current_device_index()!=0||mimo26f_kernels::CaptureGuard::active(){return Err(Error::new("local transport requires its cold actual GPU0 actor"));}
        let h3=DeviceBuf::alloc(64*48)?;let headers=DeviceBuf::alloc(64*48)?;let pointers=DeviceBuf::alloc(256)?;
        let mut record=RecordArrays::new()?;let kernel=RecordKernel::new(directory,0)?;
        let zero=0u32.to_le_bytes();if record.status.write(0,&zero).is_err(){eprintln!("local transport: cold status completion unknown; abort with actual owners live");std::process::abort();}
        Ok(Self{segment_children:None,segment_scope:None,h3,headers,pointers,record,kernel,addresses:[0;32],rows:0,
            host_profile:false,host_rounds:0,host_ns:[0;7]})
    }
    pub(crate) fn bind_local(&mut self,slots:&super::r4_local_slots::LocalSlots,rows:usize)->Result<()>{
        if self.rows!=0||self.addresses!=[0;32]||!matches!(rows,8|64)||mimo26f_kernels::current_device_index()!=0{return Err(Error::new("local transport can bind only once on its actual GPU0 worker"));}
        let tables=slots.cold_tables()?;
        let h3=crate::r4_device_protocol::ColdTables::segment_bytes(&tables.h3);let headers=crate::r4_device_protocol::ColdTables::segment_bytes(&tables.headers);
        let pointers:Vec<_>=tables.pointers.iter().flat_map(|v|v.to_le_bytes()).collect();
        if self.h3.write(0,&h3).is_err()||self.headers.write(0,&headers).is_err()||self.pointers.write(0,&pointers).is_err(){eprintln!("local transport: actual table upload completion unknown; abort with real sources and slots alive");std::process::abort();}
        self.addresses=tables.pointers;self.rows=rows;Ok(())
    }
    pub(crate) fn local_status(&self)->&DeviceBuf{&self.record.status}
    /// # Safety
    /// R owns these original descriptors, the actual slots, scope, module and
    /// shared Rc stream until every source and future root reader has retired.
    pub(crate) unsafe fn capture_local_sources(&mut self,stream:std::rc::Rc<Stream>,scope:&crate::r4_device_scope::Kernel,
        global:&crate::r4_device_scope::Shared,receive:&DeviceBuf)->Result<[mimo26f_kernels::host::RetainedGraph;2]>{
        if !matches!(self.rows,8|64)||self.addresses.contains(&0)||mimo26f_kernels::current_device_index()!=0||receive.ptr()as u64!=self.addresses[1]{return Err(Error::new("local transport source lost its actual cold binding"));}
        let dispatch=unsafe{mimo26f_kernels::host::RetainedGraph::capture_on(std::rc::Rc::clone(&stream),||{
            mimo26f_kernels::r4_parallel_copy::copy_fixed_device_descriptors_on_stream(&stream,&self.h3,&self.pointers)?;
            mimo26f_kernels::r4_parallel_copy::copy_fixed_device_descriptors_on_stream(&stream,&self.headers,&self.pointers)
        })}?;
        let returned=unsafe{mimo26f_kernels::host::RetainedGraph::capture_on(std::rc::Rc::clone(&stream),||{
            let expected=global.lock().map_err(|_|mimo26f_kernels::Error("actual global scope owner poisoned"))?;
            scope.enqueue(&stream,receive,&expected,&mut self.record).map_err(|e|mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str())))?;
            mimo26f_kernels::mimo26f::r4_device_record::check_scope(stream.as_raw(),&self.record.masks,&mut self.record.status,self.rows)?;
            mimo26f_kernels::r4_parallel_copy::copy_fixed_device_descriptors_on_stream(&stream,&self.record.segments,&self.pointers)
        })}?;Ok([dispatch,returned])
    }
}

impl DeviceRouteTransport{
    pub(super) fn check_completed_segment_status(&self,status:i32)->Result<()>{
        if status!=0{return Err(Error::new(format!("segment GPU0 original header rejected before publish: {status}")));}Ok(())
    }
}
