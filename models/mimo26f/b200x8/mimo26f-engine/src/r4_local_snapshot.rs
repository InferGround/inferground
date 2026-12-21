//! Fixed original status copies owned through the actual Root and all source readers.
use crate::{Error,Result};
use crate::r4_local_control::SnapshotBindings;
use crate::r4_qualified_library::{Identity,Module};
use mimo26f_kernels::{DeviceBuf,Stream};
#[cfg(test)]
use mimo26f_kernels::Event;
use mimo26f_kernels::host::RetainedGraph;
use std::ffi::{c_char,c_void,CStr};
use std::path::Path;
use std::rc::Rc;
use std::thread::{self,ThreadId};
const LIBRARY:Identity=Identity{file:"r516b-completed-status-fe5badd7b8747bb1b23801ab80af3c6e6ef834d22161e29f700aad838a772ce6.so",bytes:41552,fnv1a64:0x7220066f0f4c3a7e};
pub(crate) const PINNED_BYTES:usize=32;
fn error(text:impl AsRef<str>)->Error{Error::new(format!("local snapshot: {}",text.as_ref()))}
#[derive(Clone,Copy)]
#[repr(C)]
struct Copy{source:*const c_void,destination:*mut c_void,bytes:u64,kind:i32,reserved:u32}
type Inspect=unsafe extern "C" fn(*mut c_void,*const Copy,usize)->i32;
type Finish=unsafe extern "C" fn(*mut c_void,*const c_void,i32,i32)->i32;
type Diagnostic=unsafe extern "C" fn()->*const c_char;
extern "C"{fn cudaMemcpyAsync(dst:*mut c_void,src:*const c_void,bytes:usize,kind:i32,stream:*mut c_void)->i32;}
pub(crate) struct Snapshot{
    module:Module,inspect:Inspect,finish:Finish,diagnostic:Diagnostic,
    pinned:DeviceBuf,copies:Vec<Copy>,bindings:SnapshotBindings,
    stream:Rc<Stream>,thread:ThreadId,device:i32,context:usize,
    #[cfg(test)]
    injection:Option<Injection>,
}
#[derive(Clone,Copy,Debug)]
pub(crate) struct Words{pub values:[u32;8]}
impl Words{
    pub(crate) fn record(&self)->i32{self.values[0]as i32}
    pub(crate) fn route(&self)->i32{self.values[1]as i32}
    pub(crate) fn gate(&self)->i32{self.values[2]as i32}
    pub(crate) fn down(&self)->i32{self.values[3]as i32}
    pub(crate) fn returned(&self)->i32{self.values[4]as i32}
    pub(crate) fn finite(&self)->u32{self.values[5]}
    pub(crate) fn phase(&self)->u32{self.values[6]}
    pub(crate) fn epoch(&self)->u32{self.values[7]}
}
impl Snapshot{
    /// # Safety
    /// The containing actual Resources owns every source allocation and both
    /// original Contexts until the Root and all source graphs have retired.
    pub(crate) unsafe fn new(directory:&Path,stream:Rc<Stream>,bindings:SnapshotBindings)->Result<Self>{
        if mimo26f_kernels::is_stub_build()||mimo26f_kernels::CaptureGuard::active(){return Err(error("snapshot requires a cold actual CUDA owner"));}
        let device=mimo26f_kernels::current_device_index();let context=mimo26f_kernels::host::driver_context_identity()?;
        if !(0..8).contains(&device)||stream.is_capturing()?{return Err(error("snapshot requires its actual uncaptured card stream"));}
        bindings.validate(device)?;let module=Module::open(directory,LIBRARY)?;
        let inspect=unsafe{std::mem::transmute::<*mut c_void,Inspect>(module.symbol(b"mimo26f_local_snapshot_inspect\0")?)};
        let finish=unsafe{std::mem::transmute::<*mut c_void,Finish>(module.symbol(b"mimo26f_local_context_finish_observed\0")?)};
        let diagnostic=unsafe{std::mem::transmute::<*mut c_void,Diagnostic>(module.symbol(b"mimo26f_local_snapshot_error\0")?)};
        let mut pinned=DeviceBuf::alloc_pinned(PINNED_BYTES)?;pinned.write(0,&[0;PINNED_BYTES])?;
        if !pinned.is_pinned()||pinned.bytes()!=PINNED_BYTES{return Err(error("snapshot lacks its actual complete pinned allocation"));}
        #[cfg(test)]
        let injection=Injection::new(device as usize)?;
        let base=pinned.host_bytes().ok_or_else(||error("snapshot has no actual host mapping"))?.as_ptr()as usize;
        let mut copies=Vec::with_capacity(10);
        for (index,&source)in bindings.words.iter().enumerate(){
            if source==0{continue;}
            #[cfg(test)]
            if let Some(inject)=&injection{if index==inject.index{
                let host=inject.pinned.host_bytes().expect("actual test host mapping").as_ptr()as usize;
                copies.push(Copy{source:source as *const c_void,destination:host as *mut c_void,bytes:inject.bytes as u64,kind:2,reserved:0});
                copies.push(Copy{source:(host+inject.bytes)as *const c_void,destination:source as *mut c_void,bytes:4,kind:1,reserved:0});
            }}
            copies.push(Copy{source:source as *const c_void,destination:(base+4*index)as *mut c_void,bytes:4,kind:2,reserved:0});
        }
        Ok(Self{module,inspect,finish,diagnostic,pinned,copies,bindings,stream,thread:thread::current().id(),device,context,
            #[cfg(test)]injection})
    }
    fn admit(&self,stream:&Rc<Stream>)->Result<()>{
        self.module.check_owner()?;
        if self.thread!=thread::current().id()||!Rc::ptr_eq(&self.stream,stream)
            ||mimo26f_kernels::current_device_index()!=self.device||mimo26f_kernels::host::driver_context_identity()?!=self.context{
            return Err(error("snapshot reached a foreign actual owner"));
        }Ok(())
    }
    fn message(&self)->String{let p=unsafe{(self.diagnostic)()};if p.is_null(){"native completion failed without diagnostic".into()}else{unsafe{CStr::from_ptr(p)}.to_string_lossy().into_owned()}}
    /// # Safety
    /// Capture only after the original final phase kernel on this actual stream.
    /// Keep this Snapshot and every source owner alive through all future replays.
    pub(crate) unsafe fn enqueue(&self,stream:&Rc<Stream>)->Result<()>{
        self.admit(stream)?;if !mimo26f_kernels::CaptureGuard::active(){return Err(error("fixed status copies require their original capture scope"));}
        for copy in &self.copies{
            let code=unsafe{cudaMemcpyAsync(copy.destination,copy.source,copy.bytes as usize,copy.kind,stream.as_raw())};
            if code!=0{return Err(error(format!("original fixed status copy capture returned {code}")));}
        }Ok(())
    }
    pub(crate) fn inspect_source(&self,source:&RetainedGraph)->Result<()>{
        self.admit(&self.stream)?;let actual=source.source()?;
        if !std::ptr::eq(actual.stream(),&*self.stream)||actual.device()!=self.device||actual.context()!=self.context{return Err(error("snapshot source lost its actual capture owner"));}
        let code=unsafe{(self.inspect)(actual.as_raw(),self.copies.as_ptr(),self.copies.len())};
        if code!=0{return Err(error(self.message()));}Ok(())
    }
    /// # Safety
    /// The actual enclosing Root has successfully drained its accepted launch.
    /// No replay or writer may start before this read and all completion votes.
    pub(crate) unsafe fn read_after_root_drain(&self)->Result<Words>{
        self.admit(&self.stream)?;
        let raw=self.pinned.host_bytes().ok_or_else(||error("snapshot host owner disappeared"))?;
        if raw.len()!=PINNED_BYTES{return Err(error("snapshot complete host extent changed"));}
        let values:[u32;8]=std::array::from_fn(|i|u32::from_le_bytes(raw[i*4..i*4+4].try_into().expect("complete status word")));
        #[cfg(test)]
        let values={let mut values=values;if let Some(inject)=&self.injection{
            let bytes=inject.pinned.host_bytes().expect("actual retained test mapping");let original=u32::from_le_bytes(bytes[..4].try_into().expect("complete original status"));
            // A test injection must never conceal a real preexisting native error.
            values[inject.index]=retain_original_error(original,values[inject.index]);
        }values};
        if self.device!=0&&values[4]!=0{return Err(error("inactive return cell was modified"));}
        Ok(Words{values})
    }
    /// # Safety
    /// The original Root stream has actually completed the accepted graph.
    pub(crate) unsafe fn finish_context_raw(&self,raw:*mut c_void,index:usize,code:i32,device:u8)->std::result::Result<(),String>{
        self.module.check_owner().map_err(|e|e.to_string())?;
        let slot=match index{2=>0,3=>1,_=>return Err("observed Context status has a foreign role".into())};
        if device as i32!=self.device||raw as usize!=self.bindings.contexts[slot]{return Err("observed completion lost its actual Context identity".into());}
        let result=unsafe{(self.finish)(raw,self.bindings.words[index]as *const c_void,code,self.device)};
        if result==0{Ok(())}else{Err(self.message())}
    }
}
#[cfg(test)]
struct Injection{index:usize,bytes:usize,pinned:DeviceBuf,event:Event}
#[cfg(test)]
impl Injection{
    fn new(rank:usize)->Result<Option<Self>>{
        let Some(index)=crate::r4_local_s5_measurement::snapshot_target(rank)else{return Ok(None);};
        let bytes=if index==5{4}else{16};let mut pinned=DeviceBuf::alloc_pinned(bytes+4)?;pinned.write(0,&vec![0;bytes+4])?;Ok(Some(Self{index,bytes,pinned,event:Event::new_disable_timing()?}))
    }
}
#[cfg(test)]
impl Snapshot{
    pub(crate) fn arm_test_status(&mut self,expected:crate::r4_device_scope::Expected)->Result<()> {
        if let Some(inject)=&mut self.injection{
            let selected=crate::r4_local_s5_measurement::selected(self.device as usize,expected).is_some();
            let value=if selected{if inject.index==5{1u32}else{19u32}}else{0};
            inject.pinned.write(inject.bytes,&value.to_le_bytes())?;
        }Ok(())
    }
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn public_snapshot_copy_abi_and_original_signed_status_values_are_exact(){
        assert_eq!(std::mem::size_of::<Copy>(),32);assert_eq!(std::mem::offset_of!(Copy,kind),24);assert_eq!(PINNED_BYTES,32);
        let v=Words{values:[u32::MAX,2,19,0,0,1,1008,13]};assert_eq!((v.record(),v.route(),v.gate(),v.down(),v.returned(),v.finite(),v.phase(),v.epoch()),(-1,2,19,0,0,1,1008,13));
    }
    #[test]fn snapshot_cannot_open_a_native_library_or_allocate_from_cpu_declarations(){
        if mimo26f_kernels::is_stub_build(){
            let bindings=SnapshotBindings{words:[0;8],contexts:[0;2]};let stream=Rc::new(Stream::per_thread());
            assert!(unsafe{Snapshot::new(Path::new("/not-loaded"),stream,bindings)}.is_err());
        }
    }
}

impl Snapshot{
    pub(crate) fn pinned_bytes(&self)->usize{self.pinned.bytes()}
    pub(crate) fn test_pinned_bytes(&self)->usize{
        #[cfg(test)]{self.injection.as_ref().map_or(0,|v|v.pinned.bytes())}
        #[cfg(not(test))]{0}
    }
}
#[cfg(test)]
fn retain_original_error(original:u32,injected:u32)->u32{if original!=0{original}else{injected}}
#[cfg(test)]
impl Snapshot{
    pub(crate) fn note_test_observation(&self,expected:crate::r4_device_scope::Expected,words:Words){
        if let Some(inject)=&self.injection{if crate::r4_local_s5_measurement::selected(self.device as usize,expected).is_some(){
            let bytes=inject.pinned.host_bytes().expect("actual complete test mapping");
            let original=u32::from_le_bytes(bytes[..4].try_into().expect("original status word"));
            let armed=u32::from_le_bytes(bytes[inject.bytes..inject.bytes+4].try_into().expect("actual injected source word"));
            let before=bytes[..inject.bytes].to_vec();
            // This fault-only observer retains the full original 16-byte witness.
            // The qualified original copy/event helpers complete before it returns.
            let source=DeviceBuf::from_dev_ptr(self.bindings.words[inject.index]as *mut c_void,inject.bytes);
            let observed=mimo26f_kernels::host::d2h_async(&inject.pinned,0,&source,0,inject.bytes,&self.stream)
                .and_then(|_|inject.event.record(&self.stream)).and_then(|_|inject.event.sync());
            if observed.is_err(){eprintln!("local snapshot full original span completion unknown; abort with actual owners live");std::process::abort();}
            let after=inject.pinned.host_bytes().expect("actual complete test mapping")[..inject.bytes].to_vec();
            crate::r4_local_s5_measurement::trace(self.device as usize,"snapshot_status_completion_observed",serde_json::json!({"index":inject.index,"actual_status_pointer":self.bindings.words[inject.index],"actual_original_before_injection":original,"before":before,"after":after,"bytes":inject.bytes,"actual_armed_word":armed,"actual_completed_word":words.values[inject.index],"actual_root_drained":true,"pre_injection_native_error_retained":true,"stream":self.stream.as_raw()as usize,"snapshot_pinned_bytes":self.pinned.bytes(),"test_pinned_bytes":inject.pinned.bytes()}));
        }}
    }
}
#[cfg(test)]
mod injection_precedence_tests{
    use super::*;
    #[test]fn test_injection_cannot_mask_any_original_nonzero_status(){
        for original in [0,1,6,19,1008,u32::MAX]{for injected in [0,1,19]{assert_eq!(retain_original_error(original,injected),if original==0{injected}else{original});}}
    }
}
