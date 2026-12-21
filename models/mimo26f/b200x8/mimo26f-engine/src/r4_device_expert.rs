//! Fixed decode chain; actual physical bank owners outlive both typed contexts.
#![allow(dead_code)]
use super::*;
use crate::r4_device_atlas::{Atlas,Context as Banked,Projection as BankProjection};
use crate::r4_device_ops::{BridgeKernel,RecordArrays,RecordKernel,RouteArrays,RouteKernel};
use crate::r4_resident_bank::ResidentBank;
use mimo26f_kernels::{d2d_async,elementwise};

pub(super) struct DeviceRoute {
    // Executables retire before every referenced context, bank, module and scratch.
    segment_children:Option<Vec<mimo26f_kernels::r4_segment_graph::Captured>>,
    segment_scope:Option<(crate::r4_device_scope::Kernel,crate::r4_device_scope::Buffer)>,
    segment_enabled:bool,segment_directory:std::path::PathBuf,
    segment_capture_count:u64,
    segment_scope_cold_bytes:u64,segment_memory:Option<[u64;3]>,
    graphs:Option<super::expert_graphs::Cache>,capture_widen:Option<r4_group_rows::CapturedWiden>,owner:u8,
    // Contexts retire before their physical atlas and external Backend scratch.
    gu:Banked,down:Banked,atlas:Rc<Atlas>,
    record_kernel:RecordKernel,route_kernel:RouteKernel,bridge:BridgeKernel,
    record:RecordArrays,routes:RouteArrays,source_q:DeviceBuf,source_sf:DeviceBuf,shapes:DeviceBuf,
}
impl DeviceRoute {
    pub(super) fn new(owner:u8,directory:&Path,stream:Rc<Stream>,bank:ResidentBank,scratch:&mut Scratch)->Result<Self> {
        let segment=crate::r4_device_scope::requested()?;
        if segment&&super::expert_graphs::requested()?{return Err(error("MoE segment and standalone expert graphs are mutually exclusive"));}
        // Segment-only allocations and DLL loads are deferred until the root
        // has sampled all eight devices before any new cold graph work.
        let segment_scope=None;let segment_scope_cold_bytes=0;
        let capture_widen=if super::expert_graphs::requested()? {
            Some(kernel(r4_group_rows::CapturedWiden::new(Rc::clone(&stream)))?)
        }else{None};
        let atlas=Atlas::new(owner,directory,Rc::clone(&stream),bank)?;
        let mut gu=Banked::new(Rc::clone(&atlas),BankProjection::GateUp)?;
        let mut down=Banked::new(Rc::clone(&atlas),BankProjection::Down)?;
        let record_kernel=RecordKernel::new(directory,owner)?;
        let route_kernel=RouteKernel::new(directory,owner,&stream)?;
        let bridge=BridgeKernel::new(directory,owner,&stream)?;
        let record=RecordArrays::new()?;let routes=RouteArrays::new(owner)?;
        let source_q=kernel(DeviceBuf::alloc(8*H))?;let source_sf=kernel(DeviceBuf::alloc(8*(H/128)*4))?;
        let shapes=kernel(DeviceBuf::alloc(32*3*4))?;
        // SAFETY: Backend owns scratch and drops this field before scratch.
        // Both typed contexts retain the actual immutable 75-layer bank owner.
        unsafe {
            gu.bind(&routes.offsets,&routes.status,&scratch.q,&scratch.scale,&mut scratch.gu_bf16)?;
            down.bind(&routes.offsets,&routes.status,&scratch.aq,&scratch.ascale,&mut scratch.down_bf16)?;
        }
        Ok(Self{segment_children:None,segment_scope,segment_enabled:segment,segment_directory:directory.to_owned(),segment_capture_count:0,segment_scope_cold_bytes,segment_memory:None,graphs:None,capture_widen,owner,gu,down,atlas,record_kernel,route_kernel,bridge,record,routes,source_q,source_sf,shapes})
    }
    pub(super) fn bytes(&self)->(usize,usize) {
        let (gd,gp)=self.gu.bytes();let (dd,dp)=self.down.bytes();
        (self.atlas.bytes()+gd+dd+self.record.bytes()+self.routes.bytes()+self.source_q.bytes()+self.source_sf.bytes()+self.shapes.bytes()+if self.segment_scope.is_some(){32}else{0},gp+dp)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue(&mut self,stream:&Stream,s:&mut Scratch,input:&DeviceBuf,output:&mut DeviceBuf,
        epoch:u64,ordinal:u32,layer:u32,rows:usize)->Result<()> {
        let key=if self.graphs.is_some() {
            let key=self.capture_key(s,layer)?;
            self.graphs.as_ref().ok_or_else(||error("cold graph cache disappeared"))?.validate(&key)?;
            Some(key)
        }else{None};
        // The enclosing Backend guard retains every external input/output borrow
        // through a proven complete stream drain on Err, panic and success.
        unsafe {
            self.record_kernel.prepare(stream.as_raw(),input,epoch,ordinal,layer,rows,&mut self.record)?;
            d2d_async(stream,s.packed.ptr_mut(),input.ptr(),8*H*4)?;
        }
        match key {
            Some(key)=>self.graphs.as_mut().ok_or_else(||error("cold graph cache disappeared"))?.launch(&key,stream)?,
            None=>self.enqueue_core(stream,s,layer)?,
        }
        kernel(elementwise::fill_f32_device(stream,output,0.0,rows*H))?;
        // SAFETY: the qualified stable route emits unique valid cells followed
        // by bounds sentinels. Rows is eight for c1 and sixty-four for c8.
        unsafe{r4_group_rows::scatter_device_map(stream,&s.down,output,&self.routes.sorted,rows)}?;
        Ok(())
    }
    fn enqueue_core(&mut self,stream:&Stream,s:&mut Scratch,layer:u32)->Result<()> {
        kernel(act_quant::act_quant_dynamic_f32(stream,&s.packed,&mut self.source_q,&mut self.source_sf,8,H as u32,Fp8ScaleFmt::F32))?;
        unsafe {
            self.route_kernel.launch(stream,&self.record,&mut self.routes)?;
            self.bridge.launch(stream,&self.source_q,&self.source_sf,&self.routes,&mut s.q,&mut s.scale,&mut self.shapes)?;
        }
        self.gu.enqueue(layer)?;
        if mimo26f_kernels::CaptureGuard::active() {
            let bound=self.capture_widen.as_ref().ok_or_else(||error("no real cold-bound widening stream"))?;
            // SAFETY: this Backend retains all 23 actual regions through graph retirement.
            unsafe{kernel(bound.capture(stream,&s.gu_bf16,&mut s.gu,MAX_ROWS*I*2))?;}
        }else{kernel(r4_group_rows::widen(stream,&s.gu_bf16,&mut s.gu,MAX_ROWS*I*2))?;}
        let gate=view(&s.gu,0,MAX_ROWS*I*4);let up=view(&s.gu,MAX_ROWS*I*4,MAX_ROWS*I*4);
        kernel(moe::swiglu_mul(stream,&gate,&up,&mut s.act,MAX_ROWS*I))?;
        kernel(act_quant::act_quant_dynamic_f32(stream,&s.act,&mut s.aq,&mut s.ascale,MAX_ROWS as u32,I as u32,Fp8ScaleFmt::F32))?;
        self.down.enqueue(layer)?;
        if mimo26f_kernels::CaptureGuard::active() {
            let bound=self.capture_widen.as_ref().ok_or_else(||error("no real cold-bound widening stream"))?;
            // SAFETY: this Backend retains all 23 actual regions through graph retirement.
            unsafe{kernel(bound.capture(stream,&s.down_bf16,&mut s.down,MAX_ROWS*H))?;}
        }else{kernel(r4_group_rows::widen(stream,&s.down_bf16,&mut s.down,MAX_ROWS*H))?;}
        Ok(())
    }
    fn capture_key(&self,s:&Scratch,layer:u32)->Result<super::expert_graphs::Key> {
        use super::expert_graphs::{Key,Region};
        let buffers=[&self.record.ids,&self.record.masks,&self.record.status,
            &self.routes.mapping,&self.routes.safe,&self.routes.status,&self.routes.sorted,
            &self.routes.experts,&self.routes.total,&self.routes.offsets,
            &self.source_q,&self.source_sf,&self.shapes,&s.packed,&s.q,&s.scale,
            &s.gu_bf16,&s.gu,&s.act,&s.aq,&s.ascale,&s.down_bf16,&s.down];
        if buffers.iter().any(|buffer|buffer.device()!=i32::from(self.owner)) {
            return Err(error("captured buffer has a foreign actual owner"));
        }
        Ok(Key{owner:i32::from(self.owner),layer,stream:self.capture_widen.as_ref().map_or(0,r4_group_rows::CapturedWiden::stream_identity),context:kernel(mimo26f_kernels::host::driver_context_identity())?,
            contexts_and_atlas:[self.gu.graph_identity(),self.down.graph_identity(),self.atlas.graph_identity()],
            regions:std::array::from_fn(|index|Region{ptr:buffers[index].ptr() as usize,bytes:buffers[index].bytes()})})
    }
    pub(super) fn capture_all(&mut self,stream:&Stream,s:&mut Scratch)->Result<()> {
        if self.graphs.is_some()||!kernel(mimo26f_kernels::host::modules_loaded_eagerly())?
            ||mimo26f_kernels::CaptureGuard::active()||kernel(stream.is_capturing())? {
            return Err(error("expert graphs require a fresh cold eager-loading owner"));
        }
        // Prime the original status-transfer path before measuring graph allocations.
        self.gu.finish()?;self.down.finish()?;
        let before=kernel(mimo26f_kernels::host::device_memory_info())?;
        let mut slots=Vec::with_capacity(75);
        for layer in 3..78 {
            let key=self.capture_key(s,layer)?;key.validate()?;
            let graph=kernel(mimo26f_kernels::Graph::capture_on_traced(stream,||self.enqueue_core(stream,s,layer).map_err(|failure|mimo26f_kernels::Error(Box::leak(failure.to_string().into_boxed_str())))))?;
            slots.push(super::expert_graphs::Slot{key,graph});
        }
        self.gu.finish()?;self.down.finish()?;
        let after=kernel(mimo26f_kernels::host::device_memory_info())?;
        if before.1!=after.1{return Err(error("cold graph memory total changed"));}
        self.graphs=Some(super::expert_graphs::Cache::admit(slots,before.0,after.0,std::mem::size_of::<r4_group_rows::CapturedWiden>())?);
        Ok(())
    }
    fn prepare_segment_scope(&mut self,stream:Rc<Stream>)->Result<()> {
        if !self.segment_enabled||self.segment_scope.is_some()||self.capture_widen.is_some(){
            return Err(error("segment cold scope must be prepared exactly once after the global memory baseline"));
        }
        let before=kernel(mimo26f_kernels::host::device_memory_info())?;
        let scope=(crate::r4_device_scope::Kernel::new(&self.segment_directory,self.owner,&stream)?,crate::r4_device_scope::Buffer::new(self.owner)?);
        self.capture_widen=Some(kernel(r4_group_rows::CapturedWiden::new(stream))?);
        let after=kernel(mimo26f_kernels::host::device_memory_info())?;
        if before.1!=after.1||after.0>before.0{return Err(error("segment local cold memory isolation is unproven"));}
        self.segment_scope_cold_bytes=before.0-after.0;self.segment_scope=Some(scope);Ok(())
    }
    fn enqueue_segment(&mut self,stream:&Stream,s:&mut Scratch,input:&DeviceBuf,output:&mut DeviceBuf,
        global:&crate::r4_device_scope::Shared,layer:u32,rows:usize)->Result<()> {
        {
            let (kernel,local)=self.segment_scope.as_mut().ok_or_else(||error("segment has no real local scope and DLL"))?;
            // Hold the true source owner for the one recorded copy only. The
            // enclosing root also owns this same Arc for every future replay.
            let source=global.lock().map_err(|_|error("shared GPU0 scope owner poisoned"))?;
            unsafe{local.copy_from_gpu0(stream,&source)?;}
            drop(source);
            unsafe{kernel.enqueue(stream,input,local,&mut self.record)?;}
            unsafe{mimo26f_kernels::mimo26f::r4_device_record::check_scope(stream.as_raw(),&self.record.masks,&mut self.record.status,rows)?;}
        }
        unsafe{d2d_async(stream,s.packed.ptr_mut(),input.ptr(),8*H*4)?;}
        self.enqueue_core(stream,s,layer)?;
        kernel(elementwise::fill_f32_device(stream,output,0.0,rows*H))?;
        let bound=self.capture_widen.as_ref().ok_or_else(||error("segment scatter has no real cold-bound stream"))?;
        unsafe{kernel(bound.scatter(stream,&s.down,output,&self.routes.sorted,rows))}?;Ok(())
    }
    fn capture_segments(&mut self,stream:&Stream,s:&mut Scratch,input:&DeviceBuf,output:&mut DeviceBuf,
        global:&crate::r4_device_scope::Shared,rows:usize)->Result<Vec<(mimo26f_kernels::r4_segment_graph::Child,[usize;4])>> {
        if self.graphs.is_some()||self.segment_children.is_some()||self.segment_scope.is_none()
            ||!matches!(rows,8|64)||!kernel(mimo26f_kernels::host::modules_loaded_eagerly())?
            ||mimo26f_kernels::CaptureGuard::active()||kernel(stream.is_capturing())? {
            return Err(error("complete segment capture requires a healthy cold fixed actor"));
        }
        if input.device()!=i32::from(self.owner)||output.device()!=i32::from(self.owner)
            ||input.bytes()<crate::r4_device_protocol::RECEIVE_BYTES||output.bytes()<rows*H*4 {
            return Err(error("complete segment capture has foreign or undersized physical slots"));
        }
        let a=input.ptr()as usize;let ae=a.checked_add(input.bytes()).ok_or_else(||error("segment receive extent overflow"))?;
        let b=output.ptr()as usize;let be=b.checked_add(output.bytes()).ok_or_else(||error("segment output extent overflow"))?;
        if a==0||b==0||a%16!=0||b%16!=0||(a<be&&b<ae){return Err(error("segment physical receive/output aliases or is unaligned"));}
        self.gu.finish()?;self.down.finish()?;
        let before=kernel(mimo26f_kernels::host::device_memory_info())?;let mut minimum=before.0;
        let mut captures=Vec::with_capacity(75);let mut children=Vec::with_capacity(75);let mut topology=None;
        for layer in 3..78 {
            let key=self.capture_key(s,layer)?;key.validate()?;
            // SAFETY: the coordinator retains its actual round/global scope,
            // and this Backend retains every actual bank, context and scratch.
            let captured=unsafe{kernel(mimo26f_kernels::r4_segment_graph::Captured::on(stream,||{
                self.enqueue_segment(stream,s,input,output,global,layer,rows)
                    .map_err(|failure|mimo26f_kernels::Error(Box::leak(failure.to_string().into_boxed_str())))
            }))?};
            let actual=kernel(captured.topology())?;
            if actual[3]!=2||topology.is_some_and(|prior|prior!=actual){return Err(error("complete expert segment topology changed or lost its two physical copies"));}
            topology=Some(actual);children.push((captured.borrowed_child(),actual));captures.push(captured);
            let memory=kernel(mimo26f_kernels::host::device_memory_info())?;
            if memory.1!=before.1||memory.0>before.0{return Err(error("segment original capture physical memory isolation is unproven"));}
            minimum=minimum.min(memory.0);

        }
        self.gu.finish()?;self.down.finish()?;
        let after=kernel(mimo26f_kernels::host::device_memory_info())?;
        if after.1!=before.1||after.0>before.0{return Err(error("segment capture completion memory changed outside its isolated owner"));}
        self.segment_memory=Some([before.0,minimum.min(after.0),after.0]);
        self.segment_capture_count=75;self.segment_children=Some(captures);Ok(children)
    }
    fn release_segment_sources(&mut self)->Result<()> {
        if self.segment_capture_count!=75||self.segment_children.as_ref().map_or(0,Vec::len)!=75{
            return Err(error("original segment children were not completely captured or already released"));
        }
        // Called only after actual parent clones exist and their cold uploads drained.
        drop(self.segment_children.take());Ok(())
    }
    pub(super) fn graph_metrics(&self)->Option<super::expert_graphs::Metrics> {
        self.graphs.as_ref().map(super::expert_graphs::Cache::metrics)
    }
    pub(super) fn finish(&mut self)->Result<()> {
        // The original guard additionally fences the entire actor stream before
        // any borrowed pointer may return, even when one context reports failure.
        self.gu.finish()?;self.down.finish()?;
        let mut raw=[0u8;4];kernel(self.record.status.read(0,&mut raw))?;
        let record=i32::from_le_bytes(raw);kernel(self.routes.status.read(0,&mut raw))?;
        let route=i32::from_le_bytes(raw);
        if record!=0||route!=0{return Err(error(format!("device record rejected before publish: header={record} route={route}")));}
        Ok(())
    }
}

impl Backend {
    pub(crate) fn enable_device_route(&mut self,directory:&Path,bank:ResidentBank)->Result<()> {
        if self.device_route.is_some()||self.poisoned{return Err(error("device route can only bind once on a healthy expert actor"));}
        let state=DeviceRoute::new(self.owner as u8,directory,Rc::clone(&self.stream),bank,&mut self.scratch)?;
        let (device,pinned)=state.bytes();
        let transport_bytes=if crate::r4_device_scope::requested()?{9796}else{9764};
        let total=self.stats.device_bytes.checked_add(self.stats.pinned_bytes).and_then(|n|n.checked_add(device))
            .and_then(|n|n.checked_add(pinned)).and_then(|n|n.checked_add(transport_bytes)).ok_or_else(||error("device route resource ledger overflow"))?;
        if total>crate::r4_dense::GROUPED_LIMIT{return Err(error("queried decode allocations plus fixed GPU0 transport exceed the original seven MiB partition"));}
        self.stats.device_bytes+=device;self.stats.pinned_bytes+=pinned;self.device_route=Some(state);Ok(())
    }
    pub(crate) fn prepare_device_graphs(&mut self)->Result<()> {
        if self.poisoned||self.stats.rounds!=0||self.device_route.is_none() {
            return Err(error("expert graph preparation requires an unused actual route owner"));
        }
        self.poisoned=true;
        let mut guard=RoundGuard{stream:&self.stream,done:&self.done,owner:self.owner,armed:true};
        self.device_route.as_mut().ok_or_else(||error("actual route owner disappeared"))?
            .capture_all(&self.stream,&mut self.scratch)?;
        kernel(self.done.record(&self.stream))?;kernel(self.done.sync())?;
        guard.armed=false;self.poisoned=false;
        let metrics=self.device_route.as_ref().and_then(DeviceRoute::graph_metrics)
            .ok_or_else(||error("prepared graph cache has no metrics"))?;
        eprintln!("mimo26f-r4-expert-graphs-ready owner={} captures={} device_bytes={} explicit_host_bytes={} explicit_pinned_bytes=0",self.owner,metrics.captures,metrics.device_bytes,metrics.explicit_host_bytes);
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_device_record(&mut self,input:&DeviceBuf,output:&mut DeviceBuf,epoch:u64,ordinal:u32,layer:u32,rows:usize)->Result<()> {
        if self.poisoned||self.device_route.is_none(){return Err(error("device route actor unavailable or poisoned"));}
        if !matches!(rows,8|64)||!(3..78).contains(&layer)||ordinal!=layer-3
            ||mimo26f_kernels::host::current_device_index()!=self.owner
            ||[input,&*output].iter().any(|b|b.device()!=self.owner)
            ||input.bytes()<crate::r4_device_protocol::RECEIVE_BYTES||output.bytes()<rows*H*4 {
            return Err(error("fixed decode ticket, owner or complete buffer extent mismatch"));
        }
        let a=input.ptr() as usize;let b=output.ptr() as usize;
        let ae=a.checked_add(input.bytes()).ok_or_else(||error("receive span overflow"))?;
        let be=b.checked_add(output.bytes()).ok_or_else(||error("output span overflow"))?;
        if a==0||b==0||a%16!=0||b%16!=0||(a<be&&b<ae){return Err(error("decode receive/output alias or alignment mismatch"));}
        self.poisoned=true;
        let mut guard=RoundGuard{stream:&self.stream,done:&self.done,owner:self.owner,armed:true};
        let route=self.device_route.as_mut().ok_or_else(||error("device route disappeared"))?;
        let submitted=self.host_profile.then(std::time::Instant::now);
        route.enqueue(&self.stream,&mut self.scratch,input,output,epoch,ordinal,layer,rows)?;
        self.stats.host_submit_ns=self.stats.host_submit_ns.saturating_add(super::expert_graphs::elapsed_ns(submitted));
        let finished=self.host_profile.then(std::time::Instant::now);
        route.finish()?;
        self.stats.host_finish_ns=self.stats.host_finish_ns.saturating_add(super::expert_graphs::elapsed_ns(finished));
        // Context finish proves a full stream drain, including scatter following
        // both enqueues; retain an explicit last-reader event for this seam.
        kernel(self.done.record(&self.stream))?;kernel(self.done.sync())?;guard.armed=false;
        self.stats.rounds+=1;self.stats.grouped_launches+=2;self.stats.quantisers+=2;
        self.poisoned=false;Ok(())
    }
}

impl Backend {
    pub(crate) fn capture_moe_segments(&mut self,input:&DeviceBuf,output:&mut DeviceBuf,
        global:&crate::r4_device_scope::Shared,rows:usize)->Result<Vec<(mimo26f_kernels::r4_segment_graph::Child,[usize;4])>> {
        if self.poisoned||self.device_route.is_none(){return Err(error("segment capture has no healthy real route owner"));}
        let total=self.stats.device_bytes.checked_add(self.stats.pinned_bytes).and_then(|n|n.checked_add(32+9796))
            .ok_or_else(||error("segment scope resource ledger overflow"))?;
        if total>crate::r4_dense::GROUPED_LIMIT{return Err(error("segment local and global scope exceed the original seven MiB partition"));}
        self.poisoned=true;let mut guard=RoundGuard{stream:&self.stream,done:&self.done,owner:self.owner,armed:true};
        self.device_route.as_mut().ok_or_else(||error("segment route disappeared"))?.prepare_segment_scope(Rc::clone(&self.stream))?;
        self.stats.device_bytes+=32;
        let result=self.device_route.as_mut().ok_or_else(||error("segment route disappeared"))?
            .capture_segments(&self.stream,&mut self.scratch,input,output,global,rows)?;
        kernel(self.done.record(&self.stream))?;kernel(self.done.sync())?;guard.armed=false;self.poisoned=false;Ok(result)
    }
    pub(crate) fn moe_segment_memory(&self)->Result<(u64,[u64;3])> {
        let route=self.device_route.as_ref().ok_or_else(||error("segment memory has no real route owner"))?;
        Ok((route.segment_scope_cold_bytes,route.segment_memory.ok_or_else(||error("segment memory was not actually observed"))?))
    }
    pub(crate) fn release_moe_segment_sources(&mut self)->Result<()> {
        if self.poisoned{return Err(error("poisoned actor cannot release segment sources"));}
        self.device_route.as_mut().ok_or_else(||error("segment source route disappeared"))?.release_segment_sources()
    }
    pub(crate) fn finish_moe_segment(&mut self)->Result<()> {
        if self.poisoned||self.device_route.as_ref().is_none_or(|route|route.segment_capture_count!=75){
            return Err(error("segment completion has no healthy qualified capture owner"));
        }
        self.poisoned=true;let mut guard=RoundGuard{stream:&self.stream,done:&self.done,owner:self.owner,armed:true};
        self.device_route.as_mut().ok_or_else(||error("segment completion route disappeared"))?.finish()?;
        kernel(self.done.record(&self.stream))?;kernel(self.done.sync())?;guard.armed=false;
        self.stats.rounds+=1;self.stats.grouped_launches+=2;self.stats.quantisers+=2;self.poisoned=false;Ok(())
    }
}

/// Source graphs retire before the actual immutable bank, contexts and scratch.
/// The normal expert cache and forward path do not construct this preparation.
pub(crate) struct PreparedLocalExpert {
    sources: Option<Vec<mimo26f_kernels::r4_local_graph::Layer>>,
    backend: Option<Backend>,
    keys: Vec<super::expert_graphs::Key>,
    owner_thread: std::thread::ThreadId,
    memory: [u64; 3],
    topology: [usize; 3],
    explicit_host_bytes: usize,
}

const LOCAL_CORE_GRAPH_LIMIT: usize = 12 << 20;

fn local_core_bytes(before: (u64,u64), after: (u64,u64)) -> Result<usize> {
    if before.1 != after.1 {
        return Err(error("local core capture changed the actual physical memory total"));
    }
    let bytes=before.0.checked_sub(after.0).and_then(|v|usize::try_from(v).ok())
        .ok_or_else(||error("local core memory isolation is unproven"))?;
    if bytes>LOCAL_CORE_GRAPH_LIMIT {
        return Err(error("actual local core graphs exceed the original twelve MiB graph partition"));
    }
    Ok(bytes)
}

impl DeviceRoute {
    fn retained_local_sources(&mut self, stream: Rc<Stream>, scratch: &mut Scratch)
        -> Result<(Vec<mimo26f_kernels::r4_local_graph::Layer>,Vec<super::expert_graphs::Key>,[u64;3],[usize;3])>
    {
        if self.graphs.is_some() || self.segment_enabled || self.segment_children.is_some()
            || self.capture_widen.is_none() || mimo26f_kernels::CaptureGuard::active()
            || kernel(stream.is_capturing())? || !kernel(mimo26f_kernels::host::modules_loaded_eagerly())?
        {
            return Err(error("retained local sources require the unused actual fixed eager owner"));
        }
        self.gu.finish()?;self.down.finish()?;
        let before=kernel(mimo26f_kernels::host::device_memory_info())?;
        let mut minimum=before.0;
        let mut sources=Vec::with_capacity(75);let mut keys=Vec::with_capacity(75);let mut first:Option<super::expert_graphs::Key>=None;
        for layer in 3..78 {
            let key=self.capture_key(scratch,layer)?;key.validate()?;
            if let Some(mut expected)=first {expected.layer=layer;if expected!=key{return Err(error("retained source bank changed an original physical binding"));}}
            else {first=Some(key);}
            // Every captured operand belongs to the enclosing Backend: actual
            // record/routes/scratch, banked contexts, atlas, DLL and Rc stream.
            let graph=unsafe {kernel(mimo26f_kernels::host::RetainedGraph::capture_on_traced(
                Rc::clone(&stream),||self.enqueue_core(&stream,scratch,layer)
                    .map_err(|failure|mimo26f_kernels::Error(Box::leak(failure.to_string().into_boxed_str())))))?};
            keys.push(key);sources.push(mimo26f_kernels::r4_local_graph::Layer{layer,graph});
            let current=kernel(mimo26f_kernels::host::device_memory_info())?;
            local_core_bytes(before,current)?;minimum=minimum.min(current.0);
        }
        self.gu.finish()?;self.down.finish()?;
        let after=kernel(mimo26f_kernels::host::device_memory_info())?;local_core_bytes(before,after)?;
        let topology=sources[0].graph.captured_topology().ok_or_else(||error("retained native core topology was not inspected"))?;
        if sources.iter().any(|s|s.graph.captured_topology()!=Some(topology)) {
            return Err(error("actual retained core chain changed across the complete bank"));
        }
        Ok((sources,keys,[before.0,minimum.min(after.0),after.0],topology))
    }
}

impl Backend {
    /// Consume the actual Backend, not a list of allocation addresses or credits.
    pub(crate) fn prepare_retained_local_sources(mut self) -> Result<PreparedLocalExpert> {
        if self.poisoned || self.stats.rounds!=0 || self.device_route.is_none() {
            return Err(error("retained source preparation requires the unused real route Backend"));
        }
        self.poisoned=true;
        let mut guard=RoundGuard{stream:&self.stream,done:&self.done,owner:self.owner,armed:true};
        let (sources,keys,memory,topology)=self.device_route.as_mut().ok_or_else(||error("retained preparation lost the actual route"))?
            .retained_local_sources(Rc::clone(&self.stream),&mut self.scratch)?;
        kernel(self.done.record(&self.stream))?;kernel(self.done.sync())?;guard.armed=false;drop(guard);
        self.poisoned=false;
        let explicit_host_bytes=sources.capacity().checked_mul(std::mem::size_of::<mimo26f_kernels::r4_local_graph::Layer>())
            .and_then(|v|keys.capacity().checked_mul(std::mem::size_of::<super::expert_graphs::Key>()).and_then(|n|v.checked_add(n)))
            .ok_or_else(||error("retained graph explicit host ledger overflow"))?;
        Ok(PreparedLocalExpert{sources:Some(sources),backend:Some(self),keys,owner_thread:std::thread::current().id(),memory,topology,explicit_host_bytes})
    }
}

impl PreparedLocalExpert {
    fn backend(&self)->Result<&Backend> {
        if self.owner_thread!=std::thread::current().id() {return Err(error("retained bank reached a foreign actor"));}
        let backend=self.backend.as_ref().ok_or_else(||error("retained bank Backend already retired"))?;
        if mimo26f_kernels::current_device_index()!=backend.owner {return Err(error("retained bank reached a foreign physical device"));}
        Ok(backend)
    }
    pub(crate) fn stream(&self)->Result<Rc<Stream>> {Ok(Rc::clone(&self.backend()?.stream))}
    pub(crate) fn owner_stream(&self)->Result<super::OwnerStream> {self.backend()?.owner_stream()}
    pub(crate) fn validate_layer(&self,layer:u32)->Result<()> {
        let backend=self.backend()?;
        let index=layer.checked_sub(3).filter(|&v|v<75).ok_or_else(||error("retained bank layer outside original sparse trunk"))? as usize;
        let key=backend.device_route.as_ref().ok_or_else(||error("retained bank lost its actual route"))?.capture_key(&backend.scratch,layer)?;
        if self.keys.get(index)!=Some(&key) {return Err(error("retained graph lost an original bank/context/stream/span binding"));}
        Ok(())
    }
    pub(crate) fn observation(&self)->Result<([u64;3],[usize;3],usize)> {
        self.backend()?;Ok((self.memory,self.topology,self.explicit_host_bytes))
    }
    /// Move the real bank and all additional captured owners into the parent.
    ///
    /// # Safety
    /// `extra` must contain every real pre/post and peer-visible allocation,
    /// module and context owner, including during failure/panic. Both captures
    /// must use this exact retained Rc stream. The enclosing eight-owner round
    /// must drain all peers before any shared input changes or resource retires.
    pub(crate) unsafe fn attach<T>(mut self,extra:T,pre:mimo26f_kernels::host::RetainedGraph,
        post:mimo26f_kernels::host::RetainedGraph)
        -> Result<mimo26f_kernels::r4_local_graph::Parent<(Self,T)>>
    {
        self.validate_layer(3)?;self.validate_layer(77)?;
        let stream=self.stream()?;
        let sources=self.sources.take().ok_or_else(||error("retained source bank was already moved into a parent"))?;
        kernel(unsafe {mimo26f_kernels::r4_local_graph::Parent::new((self,extra),stream,pre,sources,post)})
    }
}

impl Drop for PreparedLocalExpert {
    fn drop(&mut self) {
        if let Some(backend)=&self.backend {
            if self.owner_thread!=std::thread::current().id()
                || mimo26f_kernels::current_device_index()!=backend.owner
                || backend.done.record(&backend.stream).and_then(|_|backend.done.sync()).is_err()
            {
                eprintln!("retained expert retirement cannot prove actual completion; aborting with all bank/context/graph owners live");
                std::process::abort();
            }
        }
        drop(self.sources.take());
        drop(self.backend.take());
    }
}

#[cfg(test)]
mod local_source_preparation_tests {
    use super::*;
    #[test]
    fn original_graph_reserve_is_partitioned_without_expanding_weights_budget() {
        assert_eq!(LOCAL_CORE_GRAPH_LIMIT+(4<<20),super::super::expert_graphs::GRAPH_RESERVE);
        for bytes in [0,1,LOCAL_CORE_GRAPH_LIMIT] {
            assert_eq!(local_core_bytes((1<<30,2<<30),((1<<30)-bytes as u64,2<<30)).unwrap(),bytes);
        }
        assert!(local_core_bytes((1<<30,2<<30),((1<<30)-(LOCAL_CORE_GRAPH_LIMIT+1)as u64,2<<30)).is_err());
        assert!(local_core_bytes((1<<30,2<<30),((1<<30)+1,2<<30)).is_err());
        assert!(local_core_bytes((1<<30,2<<30),(1<<30,(2<<30)+1)).is_err());
    }
    #[test]
    fn real_prepared_bank_and_source_owners_are_not_send_or_sync() {
        trait AmbiguousIfSend<A>{fn marker(){}}
        impl<T:?Sized> AmbiguousIfSend<()> for T{}
        impl<T:?Sized+Send> AmbiguousIfSend<u8> for T{}
        let _=<PreparedLocalExpert as AmbiguousIfSend<_>>::marker;
        trait AmbiguousIfSync<A>{fn marker(){}}
        impl<T:?Sized> AmbiguousIfSync<()> for T{}
        impl<T:?Sized+Sync> AmbiguousIfSync<u8> for T{}
        let _=<PreparedLocalExpert as AmbiguousIfSync<_>>::marker;
    }
}

// Broker-only actual bank qualification glue; the production forward has no caller.
#[cfg(test)]
pub(crate) struct LocalBankIo {
    input:DeviceBuf,output:DeviceBuf,
    scope:crate::r4_device_scope::Buffer,
    scope_kernel:crate::r4_device_scope::Kernel,
    rows:usize,
}
#[cfg(test)]
impl LocalBankIo {
    fn new(backend:&Backend,rows:usize)->Result<Self> {
        if !matches!(rows,8|64){return Err(error("actual bank qualification requires original fixed rows"));}
        let directory=&backend.device_route.as_ref().ok_or_else(||error("actual bank qualification lost route"))?.segment_directory;
        let mut input=kernel(DeviceBuf::alloc(crate::r4_device_protocol::RECEIVE_BYTES+128))?;
        let mut output=kernel(DeviceBuf::alloc(rows*H*4+128))?;
        kernel(input.write(0,&vec![0xa5;input.bytes()]))?;kernel(output.write(0,&vec![0xb6;output.bytes()]))?;
        Ok(Self{input,output,scope:crate::r4_device_scope::Buffer::new(backend.owner as u8)?,
            scope_kernel:crate::r4_device_scope::Kernel::new(directory,backend.owner as u8,&backend.stream)?,rows})
    }
    fn input(&self)->DeviceBuf {view(&self.input,64,crate::r4_device_protocol::RECEIVE_BYTES)}
    fn output(&self)->DeviceBuf {view(&self.output,64,self.rows*H*4)}
    pub(crate) fn upload(&mut self,raw:&[u8],epoch:u64,layer:u32)->Result<()> {
        if raw.len()!=crate::r4_device_protocol::RECEIVE_BYTES{return Err(error("actual bank complete receive extent changed"));}
        kernel(self.input.write(64,raw))?;
        unsafe{self.scope.upload_after_actual_drain(crate::r4_device_scope::Expected::new(epoch,layer-3,layer,self.rows)?)}
    }
    pub(crate) fn read_input(&self)->Result<Vec<u8>> {
        let mut raw=vec![0;self.input.bytes()];kernel(self.input.read(0,&mut raw))?;Ok(raw)
    }
    pub(crate) fn read_output(&self)->Result<Vec<u8>> {
        let mut output=vec![0;self.output.bytes()];kernel(self.output.read(0,&mut output))?;
        let mut input=vec![0;self.input.bytes()];kernel(self.input.read(0,&mut input))?;
        if input[..64]!=[0xa5;64]||input[input.len()-64..]!=[0xa5;64]
            ||output[..64]!=[0xb6;64]||output[output.len()-64..]!=[0xb6;64]{return Err(error("actual bank input/output halo changed"));}
        Ok(output)
    }
}
#[cfg(test)]
impl PreparedLocalExpert {
    pub(crate) fn qualification_io(&self,rows:usize)->Result<LocalBankIo>{LocalBankIo::new(self.backend()?,rows)}
    pub(crate) fn qualification_eager(&mut self,io:&LocalBankIo,epoch:u64,layer:u32)->Result<()> {
        self.validate_layer(layer)?;
        let backend=self.backend.as_mut().ok_or_else(||error("actual bank qualification Backend retired"))?;
        backend.run_device_record(&io.input(),&mut io.output(),epoch,layer-3,layer,io.rows)
    }
    pub(crate) fn qualification_finish(&mut self)->Result<()> {
        self.backend()?;
        self.backend.as_mut().expect("actual bank retained").device_route.as_mut().expect("actual route retained").finish()
    }
    pub(crate) fn qualification_source_identities(&self)->Result<Vec<[usize;5]>> {
        self.backend()?;
        self.sources.as_ref().ok_or_else(||error("actual bank source identities already moved"))?.iter().map(|layer|{
            let source=kernel(layer.graph.source())?;
            Ok([layer.layer as usize,unsafe{source.as_raw()}as usize,source.device()as usize,source.context(),source.stream().as_raw()as usize])
        }).collect()
    }
    pub(crate) fn qualification_parent(mut self,io:LocalBankIo)
        ->Result<mimo26f_kernels::r4_local_graph::Parent<(Self,LocalBankIo)>> {
        self.validate_layer(3)?;
        let stream=self.stream()?;
        let backend=self.backend.as_mut().expect("actual bank retained");
        let route=backend.device_route.as_mut().expect("actual route retained");
        let input=io.input();let mut output=io.output();
        // All actual allocations and both modules move into the parent's R.
        let pre=unsafe{kernel(mimo26f_kernels::host::RetainedGraph::capture_on(Rc::clone(&stream),||{
            unsafe{io.scope_kernel.enqueue(&stream,&input,&io.scope,&mut route.record)}
                .map_err(|e|mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str())))?;
            unsafe{mimo26f_kernels::mimo26f::r4_device_record::check_scope(stream.as_raw(),&route.record.masks,&mut route.record.status,io.rows)}?;
            unsafe{d2d_async(&stream,backend.scratch.packed.ptr_mut(),input.ptr(),8*H*4)}
        }))?};
        let post=unsafe{kernel(mimo26f_kernels::host::RetainedGraph::capture_on(Rc::clone(&stream),||{
            kernel(elementwise::fill_f32_device(&stream,&mut output,0.0,io.rows*H))
                .map_err(|e|mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str())))?;
            unsafe{route.capture_widen.as_ref().ok_or(mimo26f_kernels::Error("actual bank post lost its cold-bound scatter stream"))?
                .scatter(&stream,&backend.scratch.down,&mut output,&route.routes.sorted,io.rows)}
                .map_err(|e|mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str())))
        }))?};
        unsafe{self.attach(io,pre,post)}
    }
}

#[cfg(test)]
impl Backend {
    pub(crate) fn qualification_local_io(&self,rows:usize)->Result<LocalBankIo> {
        LocalBankIo::new(self,rows)
    }
}

impl Backend {
    /// Define only original logical error cells before any branch can be skipped.
    pub(crate) fn initialize_local_control_flags(&mut self)->Result<()> {
        if self.poisoned||self.stats.rounds!=0||mimo26f_kernels::CaptureGuard::active()||kernel(self.stream.is_capturing())?{return Err(error("local status initialization requires the unused actual Backend"));}
        let route=self.device_route.as_mut().ok_or_else(||error("local status initialization has no actual route"))?;
        let zero=0u32.to_le_bytes();
        if route.record.status.write(0,&zero).is_err()||route.routes.status.write(0,&zero).is_err(){eprintln!("local control: original status initialization completion unknown; abort with actual owners live");std::process::abort();}Ok(())
    }
}
impl PreparedLocalExpert {
    /// Original prefill may mutate values but never a captured physical binding.
    pub(crate) fn with_backend_completed<T>(&mut self,layer:u32,callback:impl FnOnce(&mut Backend)->Result<T>)->Result<T>{
        self.validate_layer(layer)?;
        if self.backend()?.poisoned{return Err(error("retained Backend is permanently poisoned"));}
        let stream=self.stream()?;let device=self.backend()?.owner;let context=self.keys[(layer-3)as usize].context;
        crate::r4_local_control::drain_shared_owner(&stream,self.owner_thread,device,context);
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||callback(self.backend.as_mut().expect("retained actual Backend"))));
        crate::r4_local_control::drain_shared_owner(&stream,self.owner_thread,device,context);
        let binding=self.validate_layer(layer);
        match result{
            Ok(Ok(value))=>{if binding.is_err(){self.backend.as_mut().expect("retained Backend").poisoned=true;}binding?;Ok(value)},
            Ok(Err(e))=>{self.backend.as_mut().expect("retained Backend").poisoned=true;Err(e)},
            Err(p)=>{self.backend.as_mut().expect("retained Backend").poisoned=true;std::panic::resume_unwind(p)},
        }
    }
    pub(crate) fn take_local_sources(&mut self)->Result<Vec<mimo26f_kernels::r4_local_graph::Layer>>{
        self.validate_layer(3)?;self.validate_layer(77)?;
        self.sources.take().ok_or_else(||error("actual local sources already moved into their root"))
    }
    pub(crate) fn local_status_bindings<'a>(&'a self,getter:&'a crate::r4_local_control::StatusGetter,
        phase:&'a DeviceBuf,returned:Option<&'a DeviceBuf>,finite:&'a DeviceBuf)->Result<crate::r4_local_control::StatusBindings<'a>>{
        let route=self.backend()?.device_route.as_ref().ok_or_else(||error("local status has no actual route"))?;
        Ok(crate::r4_local_control::StatusBindings{phase,record:&route.record.status,route:&route.routes.status,
            gate:route.gu.local_error_span(getter)?,down:route.down.local_error_span(getter)?,returned,finite})
    }
    pub(crate) fn finish_local_control(&mut self)->Result<()> {
        let backend=self.backend.as_mut().ok_or_else(||error("local completion lost actual Backend"))?;
        let route=backend.device_route.as_mut().ok_or_else(||error("local completion lost actual route"))?;
        // The root stream has truly drained. Observe both unchanged original
        // Context::finish calls even if one reports its first logical failure.
        let gate=route.gu.finish();let down=route.down.finish();
        let mut record=[0;4];let mut routed=[0;4];
        let record_read=kernel(route.record.status.read(0,&mut record));
        let route_read=kernel(route.routes.status.read(0,&mut routed));
        record_read?;route_read?;
        let record=i32::from_le_bytes(record);let routed=i32::from_le_bytes(routed);
        if record!=0||routed!=0||gate.is_err()||down.is_err(){
            return Err(error(format!("local original statuses record={record} route={routed} gate={:?} down={:?}",gate.as_ref().err().map(|e|e.to_string()),down.as_ref().err().map(|e|e.to_string()))));
        }
        gate?;down?;
        backend.stats.rounds+=1;backend.stats.grouped_launches+=2;backend.stats.quantisers+=2;Ok(())
    }
    pub(crate) fn local_stats(&self)->Result<super::Stats>{Ok(self.backend()?.stats())}
}

impl PreparedLocalExpert {
    /// # Safety
    /// The containing actual R owns every receive/output/scope allocation and
    /// DLL through future root retirement. All eight peer owners stay alive.
    pub(crate) unsafe fn capture_local_io(&mut self,scope:&crate::r4_device_scope::Kernel,
        _local:&mut crate::r4_device_scope::Buffer,global:&crate::r4_device_scope::Shared,
        input:&DeviceBuf,output:&mut DeviceBuf,rows:usize)->Result<(mimo26f_kernels::host::RetainedGraph,mimo26f_kernels::host::RetainedGraph)>{
        self.validate_layer(3)?;self.validate_layer(77)?;
        if !matches!(rows,8|64)||input.bytes()<crate::r4_device_protocol::RECEIVE_BYTES||output.bytes()<rows*H*4{return Err(error("local pre/post actual span geometry mismatch"));}
        let stream=self.stream()?;let backend=self.backend.as_mut().expect("retained actual Backend");let route=backend.device_route.as_mut().expect("retained original route");
        let pre={
            let source=global.lock().map_err(|_|error("actual global scope owner poisoned"))?;
            let expected=scope.bind_gpu0_expected(&stream,&source)?;
            unsafe{kernel(mimo26f_kernels::host::RetainedGraph::capture_on(Rc::clone(&stream),||{
                scope.enqueue_gpu0_expected(&stream,input,&expected,&mut route.record).map_err(|e|mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str())))?;
                mimo26f_kernels::mimo26f::r4_device_record::check_scope(stream.as_raw(),&route.record.masks,&mut route.record.status,rows)?;
                d2d_async(&stream,backend.scratch.packed.ptr_mut(),input.ptr(),8*H*4)
            }))?}
        };
        let post=unsafe{kernel(mimo26f_kernels::host::RetainedGraph::capture_on(Rc::clone(&stream),||{
            elementwise::fill_f32_device(&stream,output,0.0,rows*H).map_err(|e|mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str())))?;
            route.capture_widen.as_ref().ok_or(mimo26f_kernels::Error("local post lost its actual cold-bound scatter"))?.scatter(&stream,&backend.scratch.down,output,&route.routes.sorted,rows)
        }))?};Ok((pre,post))
    }
}

// Same original immutable core bindings; only the unused source exec is omitted.
impl DeviceRoute {
    fn retained_local_sources_without_execs(&mut self, stream: Rc<Stream>, scratch: &mut Scratch)
        -> Result<(Vec<mimo26f_kernels::r4_local_graph::Layer>,Vec<super::expert_graphs::Key>,[u64;3],[usize;3])>
    {
        if self.graphs.is_some() || self.segment_enabled || self.segment_children.is_some()
            || self.capture_widen.is_none() || mimo26f_kernels::CaptureGuard::active()
            || kernel(stream.is_capturing())? || !kernel(mimo26f_kernels::host::modules_loaded_eagerly())?
        {
            return Err(error("retained local sources require the unused actual fixed eager owner"));
        }
        self.gu.finish()?;self.down.finish()?;
        let before=kernel(mimo26f_kernels::host::device_memory_info())?;
        let mut minimum=before.0;
        let mut sources=Vec::with_capacity(75);let mut keys=Vec::with_capacity(75);let mut first:Option<super::expert_graphs::Key>=None;
        for layer in 3..78 {
            let key=self.capture_key(scratch,layer)?;key.validate()?;
            if let Some(mut expected)=first {expected.layer=layer;if expected!=key{return Err(error("retained source bank changed an original physical binding"));}}
            else {first=Some(key);}
            // Every captured operand belongs to the enclosing Backend: actual
            // record/routes/scratch, banked contexts, atlas, DLL and Rc stream.
            let graph=unsafe {kernel(mimo26f_kernels::host::RetainedGraph::capture_source_only_on_traced(
                Rc::clone(&stream),||self.enqueue_core(&stream,scratch,layer)
                    .map_err(|failure|mimo26f_kernels::Error(Box::leak(failure.to_string().into_boxed_str())))))?};
            if graph.has_standalone_executable() { return Err(error("parent-only source retained an unused executable")); }
            keys.push(key);sources.push(mimo26f_kernels::r4_local_graph::Layer{layer,graph});
            let current=kernel(mimo26f_kernels::host::device_memory_info())?;
            local_core_bytes(before,current)?;minimum=minimum.min(current.0);
        }
        self.gu.finish()?;self.down.finish()?;
        let after=kernel(mimo26f_kernels::host::device_memory_info())?;local_core_bytes(before,after)?;
        let topology=sources[0].graph.captured_topology().ok_or_else(||error("retained native core topology was not inspected"))?;
        if sources.iter().any(|s|s.graph.captured_topology()!=Some(topology)) {
            return Err(error("actual retained core chain changed across the complete bank"));
        }
        Ok((sources,keys,[before.0,minimum.min(after.0),after.0],topology))
    }
}
impl Backend {
    pub(crate) fn prepare_retained_local_sources_without_execs(mut self) -> Result<PreparedLocalExpert> {
        if self.poisoned || self.stats.rounds!=0 || self.device_route.is_none() {
            return Err(error("retained source preparation requires the unused real route Backend"));
        }
        self.poisoned=true;
        let mut guard=RoundGuard{stream:&self.stream,done:&self.done,owner:self.owner,armed:true};
        let (sources,keys,memory,topology)=self.device_route.as_mut().ok_or_else(||error("retained preparation lost the actual route"))?
            .retained_local_sources_without_execs(Rc::clone(&self.stream),&mut self.scratch)?;
        kernel(self.done.record(&self.stream))?;kernel(self.done.sync())?;guard.armed=false;drop(guard);
        self.poisoned=false;
        let explicit_host_bytes=sources.capacity().checked_mul(std::mem::size_of::<mimo26f_kernels::r4_local_graph::Layer>())
            .and_then(|v|keys.capacity().checked_mul(std::mem::size_of::<super::expert_graphs::Key>()).and_then(|n|v.checked_add(n)))
            .ok_or_else(||error("retained graph explicit host ledger overflow"))?;
        Ok(PreparedLocalExpert{sources:Some(sources),backend:Some(self),keys,owner_thread:std::thread::current().id(),memory,topology,explicit_host_bytes})
    }
}

impl PreparedLocalExpert{
    /// # Safety
    /// Snapshot contains the actual status cells after this accepted Root drained.
    pub(crate) unsafe fn finish_local_snapshot(&mut self,snapshot:&crate::r4_local_snapshot::Snapshot,words:crate::r4_local_snapshot::Words)->Result<()>{
        let backend=self.backend.as_mut().ok_or_else(||error("local completion lost actual Backend"))?;
        let route=backend.device_route.as_mut().ok_or_else(||error("local completion lost actual route"))?;
        let gate=unsafe{route.gu.finish_completed(snapshot,2,words.gate())};let down=unsafe{route.down.finish_completed(snapshot,3,words.down())};
        let record=words.record();let routed=words.route();
        if record!=0||routed!=0||gate.is_err()||down.is_err(){return Err(error(format!("local original statuses record={record} route={routed} gate={:?} down={:?}",gate.as_ref().err().map(|e|e.to_string()),down.as_ref().err().map(|e|e.to_string()))));}
        gate?;down?;backend.stats.rounds+=1;backend.stats.grouped_launches+=2;backend.stats.quantisers+=2;Ok(())
    }
}
