//! Same-owner conditional control and real native status borrows; default forward is unwired.
#![allow(dead_code)]
use crate::{Error,Result};
use crate::r4_local_completion::Flow;
use crate::r4_device_atlas::Context;
use crate::r4_device_scope::Expected;
use crate::r4_qualified_library::{Identity,Module};
use mimo26f_kernels::{DeviceBuf,Stream};
use mimo26f_kernels::host::RetainedGraph;
use mimo26f_kernels::r4_local_graph::Layer;
use std::ffi::{c_char,c_void,CStr};
use std::path::Path;
use std::ptr::NonNull;
use std::rc::Rc;
use std::thread::{self,ThreadId};
const STATUS:Identity=Identity{file:"r443i-pure-host-status-c027a962baab08d4c63718954662343e5e1bd493b75129e08627a722a2cb9118.so",bytes:17848,fnv1a64:0xc5cd6b99ceca6159};
const CONTROL:Identity=Identity{file:"r444c-local-root-b64c733725ebd29006286009ee711c46205f27616c91d1f1d65a4c65470a31b6.so",bytes:81112,fnv1a64:0xaeb40340af264fb9};
fn error(text:impl AsRef<str>)->Error{Error::new(format!("r4-local-control: {}",text.as_ref()))}
fn kernel<T>(result:mimo26f_kernels::Result<T>)->Result<T>{result.map_err(Error::from)}
fn abort(text:&str)->!{eprintln!("r4-local-control: {text}; abort with all actual owners live");std::process::abort()}
type LastError=unsafe extern "C" fn()->*const c_char;
fn api_error(code:i32,diagnostic:LastError)->Result<()> {
    if code==0{return Ok(());}
    let p=unsafe{diagnostic()};Err(error(if p.is_null(){"native control failed without diagnostic".into()}else{unsafe{CStr::from_ptr(p)}.to_string_lossy().into_owned()}))
}
type Borrow=unsafe extern "C" fn(*mut c_void,*mut *const c_void,*mut usize)->i32;
pub(crate) struct StatusGetter{module:Module,borrow:Borrow,last_error:LastError}
pub(crate) struct BorrowedStatus<'a>{owner:&'a Context,getter:&'a StatusGetter,stream:Rc<Stream>,pointer:NonNull<c_void>,context:usize,device:i32}
impl StatusGetter {
    pub(crate) fn new(directory:&Path)->Result<Self>{
        if mimo26f_kernels::is_stub_build()||mimo26f_kernels::CaptureGuard::active(){return Err(error("native status borrowing requires a cold actual CUDA actor"));}
        let module=Module::open(directory,STATUS)?;
        let borrow=unsafe{std::mem::transmute::<*mut c_void,Borrow>(module.symbol(b"mimo26f_r4_banked_error_span\0")?)};
        let last_error=unsafe{std::mem::transmute::<*mut c_void,LastError>(module.symbol(b"mimo26f_r4_banked_error_span_error\0")?)};
        Ok(Self{module,borrow,last_error})
    }
    /// # Safety
    /// Only the actual original Context may pass its own private opaque handle.
    /// This getter and that Context must remain alive through every future root reader.
    pub(crate) unsafe fn borrow_actual<'a>(&'a self,owner:&'a Context,raw:*mut c_void,stream:&Rc<Stream>)->Result<BorrowedStatus<'a>>{
        self.module.check_owner()?;
        if mimo26f_kernels::is_stub_build()||mimo26f_kernels::CaptureGuard::active()||kernel(stream.is_capturing())?{return Err(error("native status borrow refuses capture or declarations only"));}
        let context=kernel(mimo26f_kernels::host::driver_context_identity())?;
        let device=mimo26f_kernels::current_device_index();let mut pointer=std::ptr::null();let mut bytes=0;
        api_error(unsafe{(self.borrow)(raw,&mut pointer,&mut bytes)},self.last_error)?;
        if bytes!=16||pointer.is_null()||pointer as usize%16!=0{return Err(error("original Context returned an invalid actual status allocation"));}
        Ok(BorrowedStatus{owner,getter:self,stream:Rc::clone(stream),pointer:NonNull::new(pointer.cast_mut()).expect("checked pointer"),context,device})
    }
}
impl BorrowedStatus<'_>{
    fn on(&self,stream:&Rc<Stream>,device:i32,context:usize)->Result<*const u32>{
        self.getter.module.check_owner()?;
        if !Rc::ptr_eq(stream,&self.stream)||device!=self.device||context!=self.context||self.owner.graph_identity()==0{return Err(error("actual Context status borrow changed its stream or owner"));}
        Ok(self.pointer.as_ptr().cast())
    }
}
#[repr(C)]
struct Config {
    abi:u32,rank:i32,stream:*mut c_void,context:*mut c_void,
    phase_status:*mut u32,record_status:*const u32,route_status:*const u32,
    gate_status:*const u32,down_status:*const u32,return_status:*const u32,finite_flag:*const u32,
    boundary:[*mut c_void;6],dispatch:*mut c_void,expert_pre:*mut c_void,cores:[*mut c_void;75],
    expert_post:*mut c_void,returned:*mut c_void,finish:*mut c_void,
}
pub(crate) struct StatusBindings<'a>{
    pub phase:&'a DeviceBuf,pub record:&'a DeviceBuf,pub route:&'a DeviceBuf,
    pub gate:BorrowedStatus<'a>,pub down:BorrowedStatus<'a>,pub returned:Option<&'a DeviceBuf>,pub finite:&'a DeviceBuf,
}
impl StatusBindings<'_>{
    fn apply(&self,config:&mut Config,stream:&Rc<Stream>,device:i32,context:usize)->Result<()> {
        for buffer in [Some(self.phase),Some(self.record),Some(self.route),self.returned,Some(self.finite)].into_iter().flatten(){
            if !buffer.owns_device_storage()||buffer.device()!=device||buffer.bytes()<4||buffer.ptr().is_null()||buffer.ptr()as usize%4!=0{return Err(error("root status lacks its actual allocation ownership or extent"));}
        }
        if self.returned.is_some()!=(device==0){return Err(error("only GPU0 has an actual transport status owner"));}
        config.phase_status=self.phase.ptr().cast_mut().cast();config.record_status=self.record.ptr().cast();config.route_status=self.route.ptr().cast();
        config.gate_status=self.gate.on(stream,device,context)?;config.down_status=self.down.on(stream,device,context)?;
        config.return_status=self.returned.map_or(std::ptr::null(),|v|v.ptr().cast());config.finite_flag=self.finite.ptr().cast();Ok(())
    }
}
pub(crate) struct Sources {
    pub boundary:[RetainedGraph;6],pub dispatch:RetainedGraph,pub pre:RetainedGraph,
    pub cores:Vec<Layer>,pub post:RetainedGraph,pub returned:RetainedGraph,pub finish:RetainedGraph,
}
impl Sources {
    fn bind(&self,stream:&Rc<Stream>,device:i32,context:usize)->Result<Config>{
        if self.cores.len()!=75||!self.cores.iter().map(|v|v.layer).eq(3..78)
            ||self.cores.iter().any(|v|v.graph.captured_topology()!=Some([16,14,2])){return Err(error("root requires all actual original 75 fixed core sources"));}
        let raw=|graph:&RetainedGraph|->Result<*mut c_void>{
            let source=kernel(graph.source())?;
            if source.device()!=device||source.context()!=context||!std::ptr::eq(source.stream(),&**stream){return Err(error("root source lost its actual shared stream, thread or context"));}
            Ok(unsafe{source.as_raw()})
        };
        let mut boundary=[std::ptr::null_mut();6];for(i,v)in self.boundary.iter().enumerate(){boundary[i]=raw(v)?;}
        let mut cores=[std::ptr::null_mut();75];for(i,v)in self.cores.iter().enumerate(){cores[i]=raw(&v.graph)?;}
        Ok(Config{abi:1,rank:device,stream:stream.as_raw(),context:context as *mut c_void,
            phase_status:std::ptr::null_mut(),record_status:std::ptr::null(),route_status:std::ptr::null(),
            gate_status:std::ptr::null(),down_status:std::ptr::null(),return_status:std::ptr::null(),finite_flag:std::ptr::null(),
            boundary,dispatch:raw(&self.dispatch)?,expert_pre:raw(&self.pre)?,cores,expert_post:raw(&self.post)?,returned:raw(&self.returned)?,finish:raw(&self.finish)?})
    }
}
type Load=unsafe extern "C" fn()->i32;
type Create=unsafe extern "C" fn(*const Config,*mut *mut c_void)->i32;
type Call=unsafe extern "C" fn(*mut c_void)->i32;
type Launch=unsafe extern "C" fn(*mut c_void,u32)->i32;
type NativeIdentity=unsafe extern "C" fn(*mut c_void,*mut u64,usize)->i32;
struct Api{module:Module,create:Create,launch:Launch,drain:Call,poison:Call,destroy:Call,identity:NativeIdentity,last_error:LastError}
impl Api{
    fn new(directory:&Path)->Result<Self>{
        let module=Module::open(directory,CONTROL)?;
        macro_rules! symbol{($name:literal,$ty:ty)=>{unsafe{std::mem::transmute::<*mut c_void,$ty>(module.symbol(concat!($name,"\0").as_bytes())?)}};}
        let load=symbol!("mimo26f_local_root_load",Load);let create=symbol!("mimo26f_local_root_create",Create);
        let launch=symbol!("mimo26f_local_root_launch",Launch);let drain=symbol!("mimo26f_local_root_drain",Call);let poison=symbol!("mimo26f_local_root_poison",Call);let destroy=symbol!("mimo26f_local_root_destroy",Call);
        let identity=symbol!("mimo26f_local_root_identity",NativeIdentity);let last_error=symbol!("mimo26f_local_root_error",LastError);
        api_error(unsafe{load()},last_error)?;Ok(Self{module,create,launch,drain,poison,destroy,identity,last_error})
    }
}
/// Cold metadata registration completes on all eight actors before core capture baselines.
pub(crate) struct Control{api:Api}
impl Control{
    pub(crate) fn new(directory:&Path)->Result<Self>{
        if mimo26f_kernels::is_stub_build()||mimo26f_kernels::CaptureGuard::active(){return Err(error("control preload requires a cold actual CUDA actor"));}
        Ok(Self{api:Api::new(directory)?})
    }
}
/// A completed actor's proof remains on that actual actor with its real strong stream.
pub(crate) struct CompletedOwner{rank:u8,scope:Expected,phase_after:u32,stream:Rc<Stream>,thread:ThreadId,context:usize}
impl CompletedOwner{
    pub(crate) fn rank(&self)->u8{self.rank}
    pub(crate) fn scope(&self)->Expected{self.scope}
    pub(crate) fn phase_after(&self)->u32{self.phase_after}
    pub(crate) fn on_original_thread(&self)->bool{self.thread==thread::current().id()}
    pub(crate) fn stream(&self)->&Rc<Stream>{&self.stream}
    pub(crate) fn context(&self)->usize{self.context}
    #[cfg(test)]
    pub(crate) fn synthetic_for_cpu_test(rank:u8,scope:Expected,phase_after:u32)->Self{
        Self{rank,scope,phase_after,stream:Rc::new(Stream::per_thread()),thread:thread::current().id(),context:1}
    }
}
/// Every original source and actual operand owner is retained by value.
pub(crate) struct Root<R>{
    resources:Option<R>,sources:Option<Sources>,api:Option<Api>,native:*mut c_void,
    stream:Rc<Stream>,thread:ThreadId,device:i32,context:usize,poisoned:bool,pending:Option<(Expected,u32)>,
    completion:Option<Flow>,finish:fn(&mut R,Expected,u32)->Result<()>,
}
extern "C"{fn cudaStreamSynchronize(stream:*mut c_void)->i32;}
impl<R> Root<R>{
    /// # Safety
    /// R owns all captured operands, real native Contexts, banks, DLLs, phase
    /// peers, payload state and symmetric slots through every Err and panic.
    /// The registered finish callback must check the ORIGINAL native finishes,
    /// record/route/transport statuses, finite decision and exact device epoch.
    /// Every supplied source uses the same actual stream and immutable addresses.
    pub(crate) unsafe fn new(resources:R,stream:Rc<Stream>,sources:Sources,control:Control,
        bind:for<'a>fn(&'a R)->Result<StatusBindings<'a>>,finish:fn(&mut R,Expected,u32)->Result<()>)->Result<Self>{
        if mimo26f_kernels::is_stub_build(){return Err(error("conditional root requires actual CUDA"));}
        let mut root=Self{resources:Some(resources),sources:Some(sources),api:Some(control.api),native:std::ptr::null_mut(),
            stream,thread:thread::current().id(),device:mimo26f_kernels::current_device_index(),context:0,poisoned:false,pending:None,completion:None,finish};
        root.context=kernel(mimo26f_kernels::host::driver_context_identity())?;root.admit()?;
        let mut config=root.sources.as_ref().expect("retained sources").bind(&root.stream,root.device,root.context)?;
        bind(root.resources.as_ref().expect("retained resources"))?.apply(&mut config,&root.stream,root.device,root.context)?;
        let api=root.api.as_ref().expect("retained native module");
        let code=unsafe{(api.create)(&config,&mut root.native)};
        if code!=0&&!root.native.is_null(){abort("failed native create returned an unknown owner");}
        api_error(code,api.last_error)?;if root.native.is_null(){return Err(error("native create returned no actual owner"));}
        Ok(root)
    }
    fn admit(&self)->Result<()>{
        if self.poisoned||self.thread!=thread::current().id()||!(0..8).contains(&self.device)
            ||mimo26f_kernels::current_device_index()!=self.device||kernel(mimo26f_kernels::host::driver_context_identity())?!=self.context
            ||mimo26f_kernels::CaptureGuard::active()||kernel(self.stream.is_capturing())?{return Err(error("root is poisoned or accessed outside its actual uncaptured owner"));}
        if let Some(api)=&self.api{api.module.check_owner()?;}Ok(())
    }
    fn drain_actual(&self){
        if self.thread!=thread::current().id()||self.context==0||mimo26f_kernels::current_device_index()!=self.device
            ||mimo26f_kernels::host::driver_context_identity().ok()!=Some(self.context){abort("root completion reached a foreign actual owner");}
        let code=if self.native.is_null(){unsafe{cudaStreamSynchronize(self.stream.as_raw())}}else{unsafe{(self.api.as_ref().expect("retained API").drain)(self.native)}};
        if code!=0{abort("root actual stream completion failed");}
    }
    fn poison(&mut self){
        self.poisoned=true;if let Some(flow)=&mut self.completion{flow.poison();}
        if !self.native.is_null(){let api=self.api.as_ref().expect("retained native module");if unsafe{(api.poison)(self.native)}!=0{abort("failed to seal the actual poisoned native owner");}}
    }
    /// # Safety
    /// Preserve all captured bindings. New queued operands remain strongly owned
    /// through actual completion on success, Err and panic, including return frames.
    pub(crate) unsafe fn with_idle<T>(&mut self,callback:impl FnOnce(&mut R)->Result<T>)->Result<T>{
        self.admit()?;if let Some(flow)=&self.completion{flow.idle()?;}if self.pending.is_some(){return Err(error("original statuses must be checked before reusing root resources"));}
        self.drain_actual();let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||callback(self.resources.as_mut().expect("retained resources"))));
        self.drain_actual();match result{Ok(v)=>{if v.is_err(){self.poison();}v},Err(p)=>{self.poison();std::panic::resume_unwind(p)}}
    }
    pub(crate) fn launch(&mut self,scope:Expected,phase_after:u32)->Result<()>{
        self.admit()?;if let Some(flow)=&self.completion{flow.can_launch()?;}if self.pending.is_some()||phase_after<7{return Err(error("pending root or invalid completed phase generation"));}
        let api=self.api.as_ref().expect("retained native module");let result=api_error(unsafe{(api.launch)(self.native,scope.layer())},api.last_error);
        if result.is_err(){self.drain_actual();self.poison();return result;}
        self.pending=Some((scope,phase_after));if let Some(flow)=&mut self.completion{flow.launched()?;}Ok(())
    }
    pub(crate) fn complete(&mut self)->Result<CompletedOwner>{
        if self.completion.is_some(){return self.complete_observed();}
        self.admit()?;let(scope,phase_after)=self.pending.ok_or_else(||error("root has no accepted pending launch"))?;
        self.drain_actual();let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||(self.finish)(self.resources.as_mut().expect("retained resources"),scope,phase_after)));
        self.drain_actual();match result{
            Ok(Ok(()))=>{self.pending=None;Ok(CompletedOwner{rank:self.device as u8,scope,phase_after,stream:Rc::clone(&self.stream),thread:self.thread,context:self.context})},
            Ok(Err(e))=>{self.poison();Err(e)},Err(p)=>{self.poison();std::panic::resume_unwind(p)},
        }
    }
    pub(crate) fn identity(&self)->Result<[u64;9]>{
        self.admit()?;let api=self.api.as_ref().expect("retained native module");let mut out=[0;9];api_error(unsafe{(api.identity)(self.native,out.as_mut_ptr(),out.len())},api.last_error)?;Ok(out)
    }
}
impl<R> Drop for Root<R>{
    fn drop(&mut self){
        self.drain_actual();
        #[cfg(test)]
        crate::r4_local_s5_measurement::trace(self.device as usize,"root_before_destroy",serde_json::json!({"native":self.native as usize,"stream":self.stream.as_raw()as usize,"actual_sources":self.sources.as_ref().map(|s|s.cores.len()),"actual_resources_live":self.resources.is_some(),"actual_api_live":self.api.is_some()}));
        if !self.native.is_null(){if unsafe{(self.api.as_ref().expect("retained module").destroy)(self.native)}!=0{abort("native root retirement failed");}self.native=std::ptr::null_mut();}
        #[cfg(test)]
        crate::r4_local_s5_measurement::trace(self.device as usize,"root_native_destroyed",serde_json::json!({"native":self.native as usize,"sources_live":self.sources.is_some(),"resources_live":self.resources.is_some()}));
        drop(self.sources.take());
        #[cfg(test)]
        crate::r4_local_s5_measurement::trace(self.device as usize,"root_sources_retired",serde_json::json!({"sources_live":self.sources.is_some(),"resources_live":self.resources.is_some()}));
        drop(self.resources.take());
        #[cfg(test)]
        crate::r4_local_s5_measurement::trace(self.device as usize,"root_resources_retired",serde_json::json!({"sources_live":self.sources.is_some(),"resources_live":self.resources.is_some(),"api_live":self.api.is_some()}));
        drop(self.api.take());
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn root_configuration_matches_the_actual_cuda13_header(){
        assert_eq!(std::mem::size_of::<Config>(),768);
        assert_eq!(std::mem::offset_of!(Config,phase_status),24);assert_eq!(std::mem::offset_of!(Config,boundary),80);assert_eq!(std::mem::offset_of!(Config,cores),144);
    }
    #[test]
    fn actual_actor_resources_and_completion_proofs_cannot_be_sent_or_shared(){
        trait AmbiguousIfSend<A>{fn marker(){}}impl<T:?Sized>AmbiguousIfSend<()>for T{}impl<T:?Sized+Send>AmbiguousIfSend<u8>for T{}
        let _=<Root<()>as AmbiguousIfSend<_>>::marker;let _=<StatusGetter as AmbiguousIfSend<_>>::marker;let _=<CompletedOwner as AmbiguousIfSend<_>>::marker;
        trait AmbiguousIfSync<A>{fn marker(){}}impl<T:?Sized>AmbiguousIfSync<()>for T{}impl<T:?Sized+Sync>AmbiguousIfSync<u8>for T{}
        let _=<Root<()>as AmbiguousIfSync<_>>::marker;let _=<CompletedOwner as AmbiguousIfSync<_>>::marker;
    }
    #[test]
    fn stub_status_getter_refuses_before_file_or_cuda_access(){
        if mimo26f_kernels::is_stub_build(){assert!(StatusGetter::new(Path::new("/not-loaded")).is_err());}
    }
}

/// Preserve the actual Rc owner through every successful, failed or panicking callback.
pub(crate) fn drain_shared_owner(stream:&Rc<Stream>,owner_thread:ThreadId,device:i32,context:usize){
    if owner_thread!=thread::current().id()||mimo26f_kernels::current_device_index()!=device
        ||mimo26f_kernels::host::driver_context_identity().ok()!=Some(context){abort("completed callback reached a foreign actual owner");}
    if unsafe{cudaStreamSynchronize(stream.as_raw())}!=0{abort("completed callback actual stream drain failed");}
}
impl<R> Root<R>{
    pub(crate) fn poison_after_peer_failure(&mut self){self.drain_actual();self.poison();}
}

// Test-only real-resource observation; the original completion callbacks remain authoritative.
#[cfg(test)]
impl BorrowedStatus<'_>{
    pub(crate) unsafe fn s5_change_after_actual_drain(&self,stream:&Rc<Stream>,value:u32)->Result<serde_json::Value>{
        let device=mimo26f_kernels::current_device_index();let context=kernel(mimo26f_kernels::host::driver_context_identity())?;
        let pointer=self.on(stream,device,context)?;
        let mut observation=unsafe{crate::r4_local_s5_measurement::change_completed_word(pointer.cast_mut().cast(),16,value,stream)};
        observation["actual_context_owner"]=serde_json::json!(self.owner.graph_identity());Ok(observation)
    }
}
#[cfg(test)]
impl<R> Root<R>{
    /// # Safety
    /// This measurement only changes named status bytes after the ORIGINAL drain.
    /// The original pending scope and original finish callback remain unchanged.
    pub(crate) unsafe fn s5_with_completed_pending<T>(&mut self,callback:impl FnOnce(&mut R)->Result<T>)->Result<T>{
        self.admit()?;if self.pending.is_none(){return Err(error("actual fault/retirement observation needs an accepted original pending launch"));}
        self.drain_actual();
        let value=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||callback(self.resources.as_mut().expect("retained actual resources"))));
        self.drain_actual();match value{Ok(v)=>v,Err(p)=>std::panic::resume_unwind(p)}
    }
}

/// Actual cold status identities used by the fixed completion snapshot.
pub(crate) struct SnapshotBindings{pub words:[usize;8],pub contexts:[usize;2]}
impl SnapshotBindings{
    pub(crate) fn validate(&self,device:i32)->Result<()>{
        if !(0..8).contains(&device)||self.contexts.iter().any(|v|*v==0||*v%8!=0)||self.contexts[0]==self.contexts[1]
            ||(self.words[4]!=0)!=(device==0){return Err(error("snapshot actual Context or return owner changed"));}
        let mut seen=Vec::new();
        for(i,&word)in self.words.iter().enumerate(){
            if i==4&&device!=0{continue;}
            if word==0||word%4!=0||word.checked_add(4).is_none()||seen.contains(&word){return Err(error("snapshot status spans are absent, aliased or unaligned"));}seen.push(word);
        }Ok(())
    }
}
impl StatusBindings<'_>{
    pub(crate) fn snapshot_bindings(&self,epoch:&DeviceBuf,stream:&Rc<Stream>,device:i32,context:usize)->Result<SnapshotBindings>{
        let mut c=Config{abi:1,rank:device,stream:stream.as_raw(),context:context as *mut c_void,
            phase_status:std::ptr::null_mut(),record_status:std::ptr::null(),route_status:std::ptr::null(),
            gate_status:std::ptr::null(),down_status:std::ptr::null(),return_status:std::ptr::null(),finite_flag:std::ptr::null(),
            boundary:[std::ptr::null_mut();6],dispatch:std::ptr::null_mut(),expert_pre:std::ptr::null_mut(),cores:[std::ptr::null_mut();75],expert_post:std::ptr::null_mut(),returned:std::ptr::null_mut(),finish:std::ptr::null_mut()};
        self.apply(&mut c,stream,device,context)?;
        if !epoch.owns_device_storage()||epoch.device()!=device||epoch.bytes()!=4{return Err(error("snapshot phase epoch lost its actual owned arena span"));}
        let result=SnapshotBindings{words:[c.record_status as usize,c.route_status as usize,c.gate_status as usize,c.down_status as usize,c.return_status as usize,c.finite_flag as usize,c.phase_status as usize,epoch.ptr()as usize],contexts:[self.gate.owner.graph_identity(),self.down.owner.graph_identity()]};result.validate(device)?;Ok(result)
    }
}
impl<R> Root<R>{
    /// # Safety
    /// The finish callback must only observe the validated captured snapshot,
    /// mutate the original native host state, and check all original statuses.
    /// It must leave no queued work pending on success. Cold setup actually drained.
    pub(crate) unsafe fn enable_completed_observation(&mut self)->Result<()>{
        self.admit()?;let id=self.identity()?;
        if self.completion.is_some()||self.pending.is_some()||id[6]!=76||id[7]!=0||id[8]!=0{return Err(error("completed observation requires a fresh actual cold Root"));}
        self.completion=Some(Flow::Idle);Ok(())
    }
    pub(crate) fn observes_completed_snapshot(&self)->bool{self.completion.is_some()}
    /// # Safety
    /// The callback preserves fixed bindings and queues only on the original
    /// Root stream; work on another stream completes before callback success.
    /// Every new operand remains strongly owned through actual completion.
    pub(crate) unsafe fn stage_completed<T>(&mut self,callback:impl FnOnce(&mut R)->Result<T>)->Result<T>{
        self.admit()?;if self.pending.is_some(){return Err(error("pending launch cannot accept another actual input"));}
        self.completion.as_mut().ok_or_else(||error("completed staging is disabled"))?.stage()?;
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||callback(self.resources.as_mut().expect("actual retained resources"))));
        match result{Ok(Ok(v))=>Ok(v),Ok(Err(e))=>{self.drain_actual();self.poison();Err(e)},Err(p)=>{self.drain_actual();self.poison();std::panic::resume_unwind(p)}}
    }
    fn complete_observed(&mut self)->Result<CompletedOwner>{
        self.admit()?;self.completion.as_ref().expect("selected completed observation").can_complete()?;
        let(scope,phase_after)=self.pending.ok_or_else(||error("actual observed completion has no pending scope"))?;
        self.drain_actual();
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||(self.finish)(self.resources.as_mut().expect("retained resources"),scope,phase_after)));
        match result{
            Ok(Ok(()))=>{self.completion.as_mut().expect("selected completed observation").completed()?;self.pending=None;Ok(CompletedOwner{rank:self.device as u8,scope,phase_after,stream:Rc::clone(&self.stream),thread:self.thread,context:self.context})},
            Ok(Err(e))=>{self.drain_actual();self.poison();Err(e)},Err(p)=>{self.drain_actual();self.poison();std::panic::resume_unwind(p)},
        }
    }
    /// # Safety
    /// The callback must consume the actual all-owner Permit and complete its
    /// final copy/event before success. Err and panic still drain with owners live.
    pub(crate) unsafe fn publish_completed<T>(&mut self,callback:impl FnOnce(&mut R)->Result<T>)->Result<T>{
        self.admit()?;if self.pending.is_some(){return Err(error("pending launch cannot publish an actual frame"));}
        self.completion.as_mut().ok_or_else(||error("completed publication is disabled"))?.publish()?;
        let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||callback(self.resources.as_mut().expect("actual retained resources"))));
        match result{
            Ok(Ok(v))=>{self.completion.as_mut().expect("selected completed observation").published()?;Ok(v)},
            Ok(Err(e))=>{self.drain_actual();self.poison();Err(e)},Err(p)=>{self.drain_actual();self.poison();std::panic::resume_unwind(p)},
        }
    }
    #[cfg(test)]
    pub(crate) unsafe fn s5_with_known_idle<T>(&mut self,callback:impl FnOnce(&mut R)->Result<T>)->Result<T>{
        self.admit()?;self.completion.as_ref().ok_or_else(||error("test snapshot requires actual completed observation"))?.idle()?;
        if self.pending.is_some(){return Err(error("test snapshot cannot arm during an accepted launch"));}callback(self.resources.as_mut().expect("actual retained resources"))
    }
}
#[cfg(test)]
mod snapshot_binding_tests{
    use super::*;
    #[test]fn actual_snapshot_roles_refuse_missing_alias_foreign_and_wrapping_spans(){
        for rank in 0..8{
            let mut good=SnapshotBindings{words:std::array::from_fn(|i|0x10000+16*i),contexts:[0x20000,0x20010]};if rank!=0{good.words[4]=0;}good.validate(rank).unwrap();
            for index in 0..8{if index==4&&rank!=0{continue;}let mut bad=SnapshotBindings{words:good.words,contexts:good.contexts};bad.words[index]=0;assert!(bad.validate(rank).is_err());bad.words[index]=0x10001;assert!(bad.validate(rank).is_err());bad.words[index]=usize::MAX-3;assert!(bad.validate(rank).is_err());}
            let mut bad=SnapshotBindings{words:good.words,contexts:good.contexts};bad.words[1]=bad.words[0];assert!(bad.validate(rank).is_err());bad.words=good.words;bad.contexts[1]=bad.contexts[0];assert!(bad.validate(rank).is_err());bad.contexts=good.contexts;bad.words[4]=if rank==0{0}else{0x40000};assert!(bad.validate(rank).is_err());
        }
    }
}
