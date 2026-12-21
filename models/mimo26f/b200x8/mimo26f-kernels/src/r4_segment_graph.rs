// Executable reuse follows llama.cpp b3fa69955ea81c3b60e77e3c1e2224c4a826ffb9,
// ggml_cuda_graph_update_executable (MIT); incompatible updates are rejected.
//! Model-private physical graph family, adapted from SGLang graph-owner retirement.
//! The unsafe constructor takes the actual allocation/actor owners by value.
#![allow(dead_code)]
use crate::{Error,Result,Stream};
use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::rc::Rc;
use std::thread::{self,ThreadId};

const DEVICES:[i32;10]=[0,0,1,2,3,4,5,6,7,0];
const EDGES:[(usize,usize);16]=[(0,1),(0,2),(0,3),(0,4),(0,5),(0,6),(0,7),(0,8),
    (1,9),(2,9),(3,9),(4,9),(5,9),(6,9),(7,9),(8,9)];

/// A cold borrowed native child handle, never allocation ownership by itself.
#[derive(Clone,Copy,Debug)]
pub struct Child {raw:usize,device:i32,context:usize}
pub struct Layer {pub layer:u32,pub children:[Child;10]}
fn validate(layers:&[Layer])->Result {
    if !matches!(layers.len(),1|75){return Err(Error("segment graph requires one qualification layer or all 75 sparse layers"));}
    let mut contexts=[None;8];
    for (index,layer) in layers.iter().enumerate(){
        if !(3..78).contains(&layer.layer)||(layers.len()==75&&layer.layer!=index as u32+3){
            return Err(Error("segment graph layer identity or complete bank coverage mismatch"));
        }
        for (slot,child) in layer.children.iter().enumerate(){
            if child.raw==0||child.device!=DEVICES[slot]||child.context==0{
                return Err(Error("segment graph child has a null or foreign physical device/context"));
            }
            let context=&mut contexts[child.device as usize];
            if context.is_some_and(|value|value!=child.context){return Err(Error("segment graph has multiple physical contexts on one device"));}
            *context=Some(child.context);
            if layer.children[..slot].iter().any(|prior|prior.raw==child.raw){return Err(Error("segment graph reuses one child for different operations"));}
            if (1..9).contains(&slot)&&layers[..index].iter().any(|prior|prior.children[slot].raw==child.raw){
                return Err(Error("segment graph reuses a fixed expert weight graph across layers"));
            }
        }
    }
    Ok(())
}


fn scope_spans(source:usize,destination:usize,source_bytes:usize,destination_bytes:usize)->Result {
    if source==0||destination==0||source%16!=0||destination%16!=0||source_bytes!=32||destination_bytes!=32 {
        return Err(Error("segment scope requires distinct aligned complete 32-byte allocations"));
    }
    let a=source.checked_add(32).ok_or(Error("segment scope source address overflow"))?;
    let b=destination.checked_add(32).ok_or(Error("segment scope destination address overflow"))?;
    if source<b&&destination<a{return Err(Error("segment peer scope source aliases its destination"));}Ok(())
}
/// Cold UVA admission before any local scope allocation or capture.
pub fn admit_scope_device(owner:i32)->Result {
    if crate::is_stub_build()||crate::CaptureGuard::active()||!(0..8).contains(&owner)
        ||crate::current_device_index()!=owner{return Err(Error("scope device admission requires a cold actual owner"));}
    #[cfg(mimo26f_no_cuda)]
    {Err(Error("scope UVA admission requires actual CUDA"))}
    #[cfg(not(mimo26f_no_cuda))]
    {
        // CUDA 13 driver_types.h: cudaDevAttrUnifiedAddressing = 41.
        let mut unified=0;crate::check_rt(unsafe{cudaDeviceGetAttribute(&mut unified,41,owner)},"segment cudaDevAttrUnifiedAddressing")?;
        if unified!=1||owner!=0&&!crate::can_access_peer(owner,0)?{return Err(Error("captured scope requires real UVA and GPU0 P2P accessibility"));}Ok(())
    }
}
/// Copy the actual shared GPU0 scope into a retained actor-local scope.
///
/// # Safety
/// The parent owns both real allocations and all peer-access dependencies. Its
/// actual launch-stream completion precedes source update or either owner Drop.
pub unsafe fn copy_gpu0_scope(stream:&Stream,source:&crate::DeviceBuf,destination:&mut crate::DeviceBuf)->Result {
    scope_spans(source.ptr()as usize,destination.ptr()as usize,source.bytes(),destination.bytes())?;
    if crate::is_stub_build(){return Err(Error("segment peer scope requires actual CUDA"));}
    if source.device()!=0||destination.device()!=crate::current_device_index()
        ||!(0..8).contains(&destination.device())||!source.owns_device_storage()||!destination.owns_device_storage()
        ||stream.as_raw().is_null(){return Err(Error("segment peer scope requires actual retained GPU0 and local allocation owners"));}
    #[cfg(mimo26f_no_cuda)]
    {Err(Error("segment peer scope requires actual CUDA"))}
    #[cfg(not(mimo26f_no_cuda))]
    {
        // PyTorch native allocator selects UVA D2D for real cudaMalloc + P2P.
        // The enclosing cold owner admits and retains every peer dependency.
        unsafe{crate::d2d_async(stream,destination.ptr_mut(),source.ptr(),32)}
    }
}

/// Actor-affine original child graph. A parent clones it before this owner retires.
pub struct Captured {
    raw:*mut c_void,device:i32,context:usize,thread:ThreadId,_actor:PhantomData<Rc<()>>,
}
impl Captured {
    /// # Safety
    /// The caller retains all real allocations, streams, contexts and modules
    /// referenced by `work`, including on Err/panic. The enclosing actor drain
    /// must complete before any such external owner can retire.
    pub unsafe fn on(stream:&Stream,work:impl FnOnce()->Result)->Result<Self>{
        if crate::is_stub_build(){return Err(Error("segment capture requires actual CUDA before entering the body"));}
        #[cfg(mimo26f_no_cuda)]
        {let _=(stream,work);Err(Error("segment capture requires actual CUDA"))}
        #[cfg(not(mimo26f_no_cuda))]
        {
            if stream.as_raw().is_null()||crate::CaptureGuard::active()||stream.is_capturing()?
                ||!crate::host::modules_loaded_eagerly()? {
                return Err(Error("segment capture requires a cold eager-loaded actor stream"));
            }
            let device=crate::current_device_index();let context=crate::host::driver_context_identity()?;
            crate::check_rt(unsafe{cudaStreamBeginCapture(stream.as_raw(),1)},"segment cudaStreamBeginCapture")?;
            let body=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||{
                let _capture=crate::CaptureGuard::enter();work()
            }));
            let mut raw=std::ptr::null_mut();
            let ended=crate::check_rt(unsafe{cudaStreamEndCapture(stream.as_raw(),&mut raw)},"segment cudaStreamEndCapture");
            if ended.is_err()&&!raw.is_null(){abort("failed EndCapture returned an unknown child graph");}
            let discard=||{
                if !raw.is_null()&&unsafe{cudaGraphDestroy(raw)}!=0{abort("failed original child graph cleanup");}
            };
            match body {
                Err(payload)=>{discard();if let Err(error)=ended{eprintln!("segment capture secondary cleanup error: {error}");}std::panic::resume_unwind(payload);},
                Ok(Err(error))=>{discard();if let Err(secondary)=ended{eprintln!("segment capture secondary cleanup error: {secondary}");}return Err(error);},
                Ok(Ok(()))=>(),
            }
            ended?;if raw.is_null(){return Err(Error("segment successful EndCapture returned a null child"));}
            Ok(Self{raw,device,context,thread:thread::current().id(),_actor:PhantomData})
        }
    }
    pub fn borrowed_child(&self)->Child{Child{raw:self.raw as usize,device:self.device,context:self.context}}
    /// Actual node, kernel, memset and memcpy counts. Host/alloc/free nodes are refused.
    pub fn topology(&self)->Result<[usize;4]>{
        #[cfg(mimo26f_no_cuda)]
        {Err(Error("captured child topology requires actual CUDA"))}
        #[cfg(not(mimo26f_no_cuda))]
        {
            if self.thread!=thread::current().id()||crate::current_device_index()!=self.device
                ||crate::host::driver_context_identity()?!=self.context{return Err(Error("child topology accessed by a foreign physical actor"));}
            let mut count=0usize;crate::check_rt(unsafe{cudaGraphGetNodes(self.raw,std::ptr::null_mut(),&mut count)},"segment child cudaGraphGetNodes(count)")?;
            if count==0||count>256{return Err(Error("segment child operation count is outside its bounded program"));}
            let mut nodes=vec![std::ptr::null_mut();count];let expected=count;
            crate::check_rt(unsafe{cudaGraphGetNodes(self.raw,nodes.as_mut_ptr(),&mut count)},"segment child cudaGraphGetNodes(nodes)")?;
            if count!=expected{return Err(Error("segment child node count changed during inspection"));}
            let mut result=[count,0,0,0];
            for node in nodes{
                let mut kind=-1;crate::check_rt(unsafe{cudaGraphNodeGetType(node,&mut kind)},"segment child cudaGraphNodeGetType")?;
                match kind{0=>result[1]+=1,2=>result[2]+=1,1=>result[3]+=1,_=>return Err(Error("segment child contains an unqualified host, allocation or control operation"))}
            }
            Ok(result)
        }
    }

}
impl Drop for Captured {
    fn drop(&mut self){
        #[cfg(not(mimo26f_no_cuda))]
        {
            if self.thread!=thread::current().id(){abort("original child graph retired on a foreign actor");}
            if crate::set_device(self.device).is_err()||unsafe{cudaGraphDestroy(self.raw)}!=0{abort("original child graph retirement failed");}
        }
    }
}

/// All referenced physical resources are owned here, not represented by credits.
/// The type is deliberately non-Send; one coordinator accesses all parent graphs.
pub struct Family<R> {
    resources:Option<R>,stream:ManuallyDrop<Stream>,parents:Vec<*mut c_void>,executables:Vec<*mut c_void>,
    layers:Vec<u32>,thread:ThreadId,context:usize,poisoned:bool,replays:u64,qualification_retirement:bool,
    shared_executable:bool,active_index:Option<usize>,cold_updates:u64,hot_updates:u64,
    _coordinator:PhantomData<Rc<()>>,
}
impl<R> Family<R> {
    /// # Safety
    /// `resources` must contain the actual allocation and actor-pool owners of
    /// every child. The actor pools must stay idle while handles are cloned;
    /// original children remain alive until this call returns. No referenced
    /// address, bank binding, context or DLL may change during this family's life.
    pub unsafe fn new(resources:R,layers:&[Layer])->Result<Self>{
        unsafe{Self::new_observed(resources,layers,|_|Ok(()))}
    }
    /// Construct the same family and observe actual cold memory after each upload.
    ///
    /// # Safety
    /// All requirements of `new` apply. The observer may query retained owners,
    /// but must not move, replace or retire any captured allocation or binding.
    pub unsafe fn new_observed(resources:R,layers:&[Layer],observe:impl FnMut(&mut R)->Result)->Result<Self>{
        unsafe{Self::build(resources,layers,false,observe)}
    }
    /// Retain every real parent while reusing one actual executable.
    ///
    /// # Safety
    /// The original `new` ownership contract applies. Every native parent must
    /// keep identical topology, contexts and functions. CUDA also validates each
    /// update; a rejected update permanently refuses further submission.
    pub unsafe fn new_reused_observed(resources:R,layers:&[Layer],observe:impl FnMut(&mut R)->Result)->Result<Self>{
        unsafe{Self::build(resources,layers,true,observe)}
    }
    unsafe fn build(resources:R,layers:&[Layer],shared_executable:bool,mut observe:impl FnMut(&mut R)->Result)->Result<Self>{
        validate(layers)?;
        if crate::is_stub_build(){return Err(Error("physical segment family requires actual CUDA"));}
        #[cfg(mimo26f_no_cuda)]
        {let _=(resources,shared_executable,&mut observe);Err(Error("physical segment family requires actual CUDA"))}
        #[cfg(not(mimo26f_no_cuda))]
        {
            if crate::current_device_index()!=0||crate::CaptureGuard::active()
                ||!crate::host::modules_loaded_eagerly()?{
                return Err(Error("physical segment family requires the cold GPU0 coordinator"));
            }
            let context=crate::host::driver_context_identity()?;
            let mut family=Self{resources:Some(resources),stream:ManuallyDrop::new(Stream::new_nonblocking()?),
                parents:Vec::with_capacity(layers.len()),executables:Vec::with_capacity(if shared_executable{1}else{layers.len()}),
                layers:Vec::with_capacity(layers.len()),thread:thread::current().id(),context,
                poisoned:false,replays:0,qualification_retirement:false,shared_executable,active_index:None,cold_updates:0,hot_updates:0,_coordinator:PhantomData};
            for layer in layers {
                crate::set_device(0)?;let mut parent=std::ptr::null_mut();
                let made=crate::check_rt(unsafe{cudaGraphCreate(&mut parent,0)},"segment cudaGraphCreate");
                if made.is_err()&&!parent.is_null(){abort("failed GraphCreate returned an unknown parent");}
                made?;if parent.is_null(){return Err(Error("segment GraphCreate returned a null parent"));}
                family.parents.push(parent);let mut nodes=[std::ptr::null_mut();10];
                for (index,child) in layer.children.iter().enumerate(){
                    crate::set_device(child.device)?;
                    if crate::host::driver_context_identity()?!=child.context{return Err(Error("actual cloned child context changed"));}
                    let predecessors:Vec<_>=EDGES.iter().filter(|(_,to)|*to==index).map(|(from,_)|nodes[*from]).collect();
                    crate::check_rt(unsafe{cudaGraphAddChildGraphNode(&mut nodes[index],parent,
                        if predecessors.is_empty(){std::ptr::null()}else{predecessors.as_ptr()},
                        predecessors.len(),child.raw as *mut c_void)},"segment cudaGraphAddChildGraphNode")?;
                }
                crate::set_device(0)?;unsafe{inspect(parent,&nodes)}?;
                family.layers.push(layer.layer);
                if shared_executable{continue;}
                let mut executable=std::ptr::null_mut();
                let instantiated=crate::check_rt(unsafe{cudaGraphInstantiateWithFlags(&mut executable,parent,0)},"segment cudaGraphInstantiateWithFlags");
                if instantiated.is_err()&&!executable.is_null(){abort("failed instantiate returned an unknown executable");}
                instantiated?;if executable.is_null(){return Err(Error("segment instantiate returned a null executable"));}
                family.executables.push(executable);
                crate::check_rt(unsafe{cudaGraphUpload(executable,family.stream.as_raw())},"segment cudaGraphUpload")?;
                family.drain();observe(family.resources.as_mut().ok_or(Error("cold graph lost its actual owners"))?)?;
            }
            if shared_executable {
                let mut executable=std::ptr::null_mut();
                let instantiated=crate::check_rt(unsafe{cudaGraphInstantiateWithFlags(&mut executable,family.parents[0],0)},"segment shared cudaGraphInstantiateWithFlags");
                if instantiated.is_err()&&!executable.is_null(){abort("failed shared instantiate returned an unknown executable");}
                instantiated?;if executable.is_null(){return Err(Error("segment shared instantiate returned a null executable"));}
                family.executables.push(executable);family.active_index=Some(0);
                crate::check_rt(unsafe{cudaGraphUpload(executable,family.stream.as_raw())},"segment shared cold cudaGraphUpload")?;
                family.drain();observe(family.resources.as_mut().ok_or(Error("cold shared graph lost its actual owners"))?)?;
                for index in 1..family.parents.len(){
                    family.update_executable(index,true)?;
                    crate::check_rt(unsafe{cudaGraphUpload(executable,family.stream.as_raw())},"segment updated cold cudaGraphUpload")?;
                    family.drain();observe(family.resources.as_mut().ok_or(Error("cold updated graph lost its actual owners"))?)?;
                }
                // Exercise the wrap back to the actual first layer before any
                // accepted record. Include its complete memory peak as well.
                family.update_executable(0,true)?;
                crate::check_rt(unsafe{cudaGraphUpload(executable,family.stream.as_raw())},"segment restored cold cudaGraphUpload")?;
                family.drain();observe(family.resources.as_mut().ok_or(Error("cold restored graph lost its actual owners"))?)?;
            }
            family.drain();Ok(family)
        }
    }
    #[cfg(not(mimo26f_no_cuda))]
    fn update_executable(&mut self,index:usize,cold:bool)->Result {
        self.check()?;
        if !self.shared_executable||self.executables.len()!=1||index>=self.parents.len()||crate::CaptureGuard::active(){
            return Err(Error("segment executable update requires its one actual cold-bound owner and parent"));
        }
        let count=if cold{self.cold_updates}else{self.hot_updates};
        let next=count.checked_add(1).ok_or(Error("segment actual update counter overflow"))?;
        self.poisoned=true;self.drain();
        let mut info=UpdateInfo{result:-1,error_node:std::ptr::null_mut(),error_from_node:std::ptr::null_mut()};
        let status=unsafe{cudaGraphExecUpdate(self.executables[0],self.parents[index],&mut info)};
        if status!=0||info.result!=0{eprintln!("R4_SEGMENT_UPDATE_ERROR layer={} runtime={status} result={} error_node={:?} error_from_node={:?}",self.layers[index],info.result,info.error_node,info.error_from_node);}
        if status!=0||info.result!=0{self.save_rejected_update_graphs(index);}
        crate::check_rt(status,"segment cudaGraphExecUpdate")?;update_success(status,info.result)?;
        self.active_index=Some(index);if cold{self.cold_updates=next;}else{self.hot_updates=next;}
        self.poisoned=false;Ok(())
    }
    #[cfg(not(mimo26f_no_cuda))]
    fn save_rejected_update_graphs(&self,index:usize){
        if std::env::var("IG_MIMO26F_R4_MOE_PARENT_GATE").as_deref()!=Ok("1")||std::env::var_os("IG_MIMO26F_RUN_ID").is_none(){return;}
        let Some(root)=std::env::var_os("IG_MIMO26F_R4_OUTPUT")else{return;};let root=std::path::PathBuf::from(root);
        if !root.is_absolute(){return;}let folder=root.join("rejected-update-graphs");
        if std::fs::create_dir(&folder).is_err(){return;}
        // Actual parent handles stay owned by self throughout these host graph
        // queries. Preserve the primary update status regardless of dump status.
        for (name,slot)in [("previous-parent",self.active_index),("requested-parent",Some(index))]{
            let Some(graph)=slot.and_then(|slot|self.parents.get(slot)).copied()else{continue;};
            let path=folder.join(format!("{name}.dot"));
            let Ok(path)=std::ffi::CString::new(path.as_os_str().as_encoded_bytes())else{continue;};
            let status=unsafe{cudaGraphDebugDotPrint(graph,path.as_ptr(),1)};
            eprintln!("R4_SEGMENT_UPDATE_GRAPH_EVIDENCE parent={name} status={status}");
        }
    }
    #[cfg(not(mimo26f_no_cuda))]
    fn selected_executable(&mut self,index:usize)->Result<*mut c_void>{
        if self.shared_executable{
            if self.active_index!=Some(index){self.update_executable(index,false)?;}
            self.executables.first().copied().ok_or(Error("segment shared executable owner is absent"))
        }else{self.executables.get(index).copied().ok_or(Error("segment layer executable owner is absent"))}
    }
    fn check(&self)->Result {
        if self.thread!=thread::current().id()||self.poisoned||crate::current_device_index()!=0{
            return Err(Error("segment family is poisoned or accessed by a foreign coordinator/device"));
        }
        #[cfg(not(mimo26f_no_cuda))]
        if crate::host::driver_context_identity()?!=self.context{return Err(Error("segment coordinator physical context changed"));}
        Ok(())
    }
    fn drain(&self){
        #[cfg(not(mimo26f_no_cuda))]
        {
            if self.qualification_retirement{eprintln!("R4_MOE_ROOT_RETIREMENT actual_stream_drain_begin");}
            if crate::set_device(0).is_err()||unsafe{cudaStreamSynchronize(self.stream.as_raw())}!=0{
                abort("actual multi-device root completion unknown; retain every real owner");
            }
            if self.qualification_retirement{eprintln!("R4_MOE_ROOT_RETIREMENT actual_stream_drain_end code=0");}
        }
    }
    /// # Safety
    /// The caller keeps every captured address and binding unchanged while
    /// accessing the actual resource owner. All non-root work must independently
    /// complete before returning. This never lends a pending root's storage.
    pub unsafe fn idle_resources(&mut self)->Result<&mut R>{
        self.check()?;self.drain();self.resources.as_mut().ok_or(Error("segment actual resource owner is absent"))
    }
    /// Complete a whole cross-device parent before returning any result borrow.
    ///
    /// # Safety
    /// Actual staged inputs must be complete, and the global device scope must
    /// match `layer` and the caller's accepted epoch/ordinal/rows. No other stream
    /// may mutate a captured allocation until this call completes.
    pub unsafe fn run(&mut self,layer:u32)->Result{
        self.check()?;let index=self.layers.iter().position(|value|*value==layer)
            .ok_or(Error("segment requested a layer outside its physical graph bank"))?;
        #[cfg(mimo26f_no_cuda)]
        {let _=index;Err(Error("segment replay requires actual CUDA"))}
        #[cfg(not(mimo26f_no_cuda))]
        {
            let executable=self.selected_executable(index)?;self.poisoned=true;
            let launched=crate::check_rt(unsafe{cudaGraphLaunch(executable,self.stream.as_raw())},"segment cudaGraphLaunch");
            // Even a failed launch may have submitted work. R remains owned by
            // self until this actual launch stream is known to have completed.
            self.drain();launched?;self.replays+=1;self.poisoned=false;Ok(())
        }
    }
    /// Consume this exact physical owner with a truly pending root in a broker probe.
    ///
    /// # Safety
    /// All normal `run` input requirements apply. `delay` must retain its actual
    /// qualified DLL owner until this call returns, enqueue on the supplied exact
    /// root stream, and leave all captured physical addresses unchanged.
    pub unsafe fn retire_pending_for_qualification(mut self,layer:u32,delay:impl FnOnce(&Stream)->Result)->Result {
        if std::env::var("IG_MIMO26F_R4_MOE_PARENT_GATE").as_deref()!=Ok("1")||std::env::var("IG_MIMO26F_RUN_ID").is_err(){
            return Err(Error("pending physical retirement is restricted to an explicit qualification run (IG_MIMO26F_RUN_ID)"));
        }
        self.check()?;let index=self.layers.iter().position(|value|*value==layer)
            .ok_or(Error("pending retirement layer is outside the actual parent bank"))?;
        #[cfg(mimo26f_no_cuda)]
        {let _=(index,delay);Err(Error("pending retirement requires actual CUDA"))}
        #[cfg(not(mimo26f_no_cuda))]
        {
            // Select and update before the qualified delay. No update or drain
            // is inserted between its true pending work and the actual launch.
            let executable=self.selected_executable(index)?;
            let done=crate::Event::new_disable_timing()?;self.qualification_retirement=true;self.poisoned=true;
            let original=(||{
                delay(&self.stream)?;
                crate::check_rt(unsafe{cudaGraphLaunch(executable,self.stream.as_raw())},"pending qualification actual cudaGraphLaunch")?;
                done.record(&self.stream)?;let status=done.query_raw();
                eprintln!("R4_MOE_ROOT_RETIREMENT actual_pending_query code={status}");
                if status!=600{return Err(Error("pending physical root query did not return actual CUDA NotReady"));}Ok(())
            })();
            // Drop itself must drain the real launch stream before releasing R.
            // The retained external event is not a substitute for that drain.
            drop(self);done.sync()?;eprintln!("R4_MOE_ROOT_RETIREMENT external_completion_after_owner_drop code=0");original
        }
    }
    pub fn replays(&self)->u64{self.replays}
    pub fn executable_count(&self)->usize{self.executables.len()}
    pub fn cold_updates(&self)->u64{self.cold_updates}
    pub fn hot_updates(&self)->u64{self.hot_updates}
    pub fn explicit_host_bytes(&self)->usize{
        std::mem::size_of::<Self>()+self.parents.capacity()*std::mem::size_of::<*mut c_void>()
            +self.executables.capacity()*std::mem::size_of::<*mut c_void>()
            +self.layers.capacity()*std::mem::size_of::<u32>()
    }
}
impl<R> Drop for Family<R> {
    fn drop(&mut self){
        #[cfg(not(mimo26f_no_cuda))]
        {
            if self.thread!=thread::current().id(){abort("physical graph family retired on a foreign coordinator");}
            self.drain();
            if self.qualification_retirement{eprintln!("R4_MOE_ROOT_RETIREMENT graph_destroy_begin");}
            for executable in self.executables.drain(..){if unsafe{cudaGraphExecDestroy(executable)}!=0{abort("physical parent executable retirement failed");}}
            for parent in self.parents.drain(..){if unsafe{cudaGraphDestroy(parent)}!=0{abort("physical parent graph retirement failed");}}
            if self.qualification_retirement{eprintln!("R4_MOE_ROOT_RETIREMENT graph_destroy_end actual_resources_drop_begin");}
            // The real pools may select their own devices during destruction.
            // The root owns this exact handle and checks its destruction rather
            // than delegating to the legacy Stream's unchecked Drop behavior.
            drop(self.resources.take());
            if self.qualification_retirement{eprintln!("R4_MOE_ROOT_RETIREMENT actual_resources_drop_end");}
            if crate::set_device(0).is_err(){abort("root device restore after physical owners retired failed");}
            if unsafe{cudaStreamDestroy(self.stream.as_raw())}!=0{abort("actual root stream retirement failed");}
        }
    }
}
#[cfg(not(mimo26f_no_cuda))]
fn abort(message:&str)->!{eprintln!("r4-segment-graph: {message}; abort with remaining physical owners alive");std::process::abort()}

#[cfg(not(mimo26f_no_cuda))]
unsafe fn inspect(parent:*mut c_void,nodes:&[*mut c_void;10])->Result{
    let mut count=0usize;crate::check_rt(unsafe{cudaGraphGetNodes(parent,std::ptr::null_mut(),&mut count)},"segment cudaGraphGetNodes(count)")?;
    if count!=10{return Err(Error("segment native parent has an unexpected node count"));}
    let mut actual=[std::ptr::null_mut();10];crate::check_rt(unsafe{cudaGraphGetNodes(parent,actual.as_mut_ptr(),&mut count)},"segment cudaGraphGetNodes(nodes)")?;
    if count!=10||actual.iter().any(|node|node.is_null()||!nodes.contains(node))||nodes.iter().any(|node|actual.iter().filter(|other|*other==node).count()!=1){
        return Err(Error("segment actual native child handles differ from its complete DAG"));
    }
    let mut edges=0usize;crate::check_rt(unsafe{cudaGraphGetEdges(parent,std::ptr::null_mut(),std::ptr::null_mut(),std::ptr::null_mut(),&mut edges)},"segment cudaGraphGetEdges(count)")?;
    if edges!=16{return Err(Error("segment actual dependency edge count differs"));}
    let mut from=[std::ptr::null_mut();16];let mut to=from;
    crate::check_rt(unsafe{cudaGraphGetEdges(parent,from.as_mut_ptr(),to.as_mut_ptr(),std::ptr::null_mut(),&mut edges)},"segment cudaGraphGetEdges(edges)")?;
    if edges!=16{return Err(Error("segment native edge count changed while inspecting"));}
    let mut seen=std::collections::BTreeSet::new();
    for (from,to) in from.into_iter().zip(to){
        let a=nodes.iter().position(|node|*node==from).ok_or(Error("segment edge source is foreign"))?;
        let b=nodes.iter().position(|node|*node==to).ok_or(Error("segment edge target is foreign"))?;
        if !EDGES.contains(&(a,b))||!seen.insert((a,b)){return Err(Error("segment actual edge differs from full dispatch/expert/return dependencies"));}
    }
    Ok(())
}
#[cfg(not(mimo26f_no_cuda))]
extern "C" {
    fn cudaDeviceGetAttribute(value:*mut i32,attribute:i32,device:i32)->i32;
    fn cudaStreamBeginCapture(stream:*mut c_void,mode:u32)->i32;
    fn cudaStreamEndCapture(stream:*mut c_void,graph:*mut *mut c_void)->i32;
    fn cudaStreamSynchronize(stream:*mut c_void)->i32;
    fn cudaStreamDestroy(stream:*mut c_void)->i32;
    fn cudaGraphCreate(graph:*mut *mut c_void,flags:u32)->i32;
    fn cudaGraphAddChildGraphNode(node:*mut *mut c_void,graph:*mut c_void,dependencies:*const *mut c_void,count:usize,child:*mut c_void)->i32;
    fn cudaGraphGetNodes(graph:*mut c_void,nodes:*mut *mut c_void,count:*mut usize)->i32;
    fn cudaGraphNodeGetType(node:*mut c_void,kind:*mut i32)->i32;
    fn cudaGraphGetEdges(graph:*mut c_void,from:*mut *mut c_void,to:*mut *mut c_void,data:*mut c_void,count:*mut usize)->i32;
    fn cudaGraphInstantiateWithFlags(exec:*mut *mut c_void,graph:*mut c_void,flags:u64)->i32;
    fn cudaGraphUpload(exec:*mut c_void,stream:*mut c_void)->i32;
    fn cudaGraphLaunch(exec:*mut c_void,stream:*mut c_void)->i32;
    fn cudaGraphExecDestroy(exec:*mut c_void)->i32;
    fn cudaGraphDestroy(graph:*mut c_void)->i32;
}

#[cfg(test)]
mod tests {
    use super::*;
    fn layer(layer:u32)->Layer{Layer{layer,children:std::array::from_fn(|i|Child{raw:layer as usize*16+i+1,device:DEVICES[i],context:0x100+DEVICES[i]as usize})}}
    #[test]
    fn complete_layer_bank_uses_distinct_expert_graphs_and_fixed_actual_contexts(){
        assert!(validate(&[layer(3)]).is_ok());let mut bank:Vec<_>=(3..78).map(layer).collect();assert!(validate(&bank).is_ok());
        bank[74].children[1].raw=bank[0].children[1].raw;assert!(validate(&bank).is_err());
        bank=(3..78).map(layer).collect();bank[74].layer=76;assert!(validate(&bank).is_err());
    }
    #[test]
    fn raw_handle_device_context_and_incomplete_bank_are_rejected(){
        assert!(validate(&[]).is_err());assert!(validate(&[layer(3),layer(4)]).is_err());
        for i in 0..10{
            let mut one=layer(3);one.children[i].raw=0;assert!(validate(&[one]).is_err());
            let mut one=layer(3);one.children[i].device=8;assert!(validate(&[one]).is_err());
            let mut one=layer(3);one.children[i].context=0;assert!(validate(&[one]).is_err());
        }
        let mut one=layer(3);one.children[9].context+=1;assert!(validate(&[one]).is_err());
        let mut one=layer(3);one.children[9]=one.children[0];assert!(validate(&[one]).is_err());
        for id in [0,2,78,u32::MAX]{assert!(validate(&[layer(id)]).is_err());}
    }

    #[test]
    fn peer_scope_span_checks_preserve_adjacent_allocations_and_reject_wrap_or_alias(){
        assert!(scope_spans(0x1000,0x1020,32,32).is_ok());
        assert!(scope_spans(0x1020,0x1000,32,32).is_ok());
        for (a,b,n,m)in [(0,0x2000,32,32),(0x1001,0x2000,32,32),
            (0x1000,0x2001,32,32),(0x1000,0x1010,32,32),(0x1000,0x1000,32,32),
            (usize::MAX-15,0x1000,32,32),(0x1000,usize::MAX-15,32,32),
            (0x1000,0x2000,31,32),(0x1000,0x2000,32,33)]{
            assert!(scope_spans(a,b,n,m).is_err());
        }
    }

    #[test]
    fn exact_dag_has_dispatch_to_all_experts_then_all_experts_to_return(){
        for slot in 1..9{assert!(EDGES.contains(&(0,slot)));assert!(EDGES.contains(&(slot,9)));}
        assert_eq!(EDGES.len(),16);assert!(EDGES.iter().all(|(from,to)|from<to));
    }
    #[test]
    fn stub_refuses_capture_before_body_and_drops_the_actual_constructor_resource(){
        if !crate::is_stub_build(){return;}
        let entered=std::cell::Cell::new(false);let stream=Stream::per_thread();
        assert!(unsafe{Captured::on(&stream,||{entered.set(true);Ok(())})}.is_err());assert!(!entered.get());
        struct Actual(std::sync::Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for Actual{fn drop(&mut self){self.0.fetch_add(1,std::sync::atomic::Ordering::SeqCst);}}
        let dropped=std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        assert!(unsafe{Family::new(Actual(dropped.clone()),&[layer(3)])}.is_err());
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst),1);
        assert!(unsafe{Family::new_reused_observed(Actual(dropped.clone()),&[layer(3)],|_|{entered.set(true);Ok(())})}.is_err());
        assert!(!entered.get());assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst),2);
    }
}

// Actual CUDA13 runtime header ABI, checked by the SDK-only layout probe.
#[repr(C)]
#[cfg_attr(mimo26f_no_cuda,allow(dead_code))]
struct UpdateInfo {result:i32,error_node:*mut c_void,error_from_node:*mut c_void}
#[cfg_attr(mimo26f_no_cuda,allow(dead_code))]
fn update_success(runtime:i32,result:i32)->Result {
    if runtime!=0||result!=0{return Err(Error("segment executable update did not report both actual success values"));}Ok(())
}
#[cfg(not(mimo26f_no_cuda))]
extern "C" {
    fn cudaGraphExecUpdate(executable:*mut c_void,parent:*mut c_void,info:*mut UpdateInfo)->i32;
    fn cudaGraphDebugDotPrint(parent:*mut c_void,path:*const std::ffi::c_char,flags:u32)->i32;
}
#[cfg(test)]
mod update_tests {
    use super::*;
    #[test]
    fn update_result_layout_matches_the_actual_cuda13_header(){
        assert_eq!(std::mem::size_of::<UpdateInfo>(),24);
        assert_eq!(std::mem::offset_of!(UpdateInfo,result),0);
        assert_eq!(std::mem::offset_of!(UpdateInfo,error_node),8);
        assert_eq!(std::mem::offset_of!(UpdateInfo,error_from_node),16);
    }
    #[test]
    fn both_runtime_and_update_result_must_succeed(){
        update_success(0,0).unwrap();
        for runtime in [-1,0,1,900,910]{for result in -1..=8{if(runtime,result)!=(0,0){assert!(update_success(runtime,result).is_err());}}}
    }
}
