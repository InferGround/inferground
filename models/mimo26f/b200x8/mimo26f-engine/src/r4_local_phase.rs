//! Actual single-allocation phase state and all-eight peer owners for the local root.
#![allow(dead_code)]
use crate::{Error,Result};
use crate::r4_qualified_library::{Identity,Module};
use mimo26f_kernels::{DeviceBuf,Stream};
use mimo26f_kernels::host::RetainedGraph;
use std::ffi::c_void;
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc,Mutex};
const H:usize=24576;
const BYTES:usize=663624;
const INPUT:usize=0;const A:usize=H;const B:usize=2*H;const OUTPUT:usize=3*H;
const SIGNALS:usize=OUTPUT+3*8*H;const EPOCH:usize=SIGNALS+64;const STATUS:usize=EPOCH+4;
const LIBRARY:Identity=Identity{file:"r443c-phase-split-45693f7726d4b99066a88899f73caccac1e693cfb0f5ffd2cb4caacfc3ef7e97.so",bytes:39960,fnv1a64:0x7821e7eceff577f0};
fn error(text:impl AsRef<str>)->Error{Error::new(format!("r4-local-phase: {}",text.as_ref()))}
fn kernel<T>(value:mimo26f_kernels::Result<T>)->Result<T>{value.map_err(Error::from)}
fn abort(text:&str)->!{eprintln!("r4-local-phase: {text}; abort with all actual owners live");std::process::abort()}
#[repr(C)]
struct Params{inputs:[*mut c_void;8],signals:[*mut u32;8],a:*const c_void,b:*const c_void,output:*mut c_void,
    epoch:*mut u32,status:*mut u32,timeout_cycles:u64,row_bytes:u32,rank:i32,skipped_rank:i32,reserved:u32}
type Load=unsafe extern "C" fn()->i32;
type Validate=unsafe extern "C" fn(*const Params)->i32;
type Enqueue=unsafe extern "C" fn(*const Params,*mut c_void,i32,i32)->i32;
pub(crate) struct Library{module:Module,validate:Validate,enqueue:Enqueue,stream:Rc<Stream>,device:i32,context:usize}
impl Library{
    pub(crate) fn new(directory:&Path,stream:Rc<Stream>)->Result<Self>{
        if mimo26f_kernels::is_stub_build()||mimo26f_kernels::CaptureGuard::active(){return Err(error("phase library requires a real cold CUDA actor"));}
        if kernel(stream.is_capturing())?{return Err(error("phase cold load refuses an actual capture"));}
        let device=mimo26f_kernels::current_device_index();if !(0..8).contains(&device){return Err(error("phase requires one of eight actual owners"));}
        let context=kernel(mimo26f_kernels::host::driver_context_identity())?;let module=Module::open(directory,LIBRARY)?;
        let load=unsafe{std::mem::transmute::<*mut c_void,Load>(module.symbol(b"phase_probe_load\0")?)};
        let validate=unsafe{std::mem::transmute::<*mut c_void,Validate>(module.symbol(b"phase_probe_validate\0")?)};
        let enqueue=unsafe{std::mem::transmute::<*mut c_void,Enqueue>(module.symbol(b"phase_probe_enqueue\0")?)};
        let code=unsafe{load()};if code!=0{return Err(error(format!("cold original phase function load returned {code}")));}
        Ok(Self{module,validate,enqueue,stream,device,context})
    }
    fn admit(&self)->Result<()>{
        self.module.check_owner()?;
        if mimo26f_kernels::current_device_index()!=self.device||kernel(mimo26f_kernels::host::driver_context_identity())?!=self.context
            ||mimo26f_kernels::CaptureGuard::active()||kernel(self.stream.is_capturing())?{return Err(error("phase cold operation reached a foreign or capturing actual owner"));}Ok(())
    }
}
struct Arena{allocation:Mutex<DeviceBuf>,owner:i32,context:usize,base:usize}
impl Arena{
    fn new(owner:i32,context:usize)->Result<Arc<Self>>{
        let mut allocation=kernel(DeviceBuf::alloc(BYTES))?;
        if !allocation.owns_device_storage()||allocation.device()!=owner||allocation.bytes()!=BYTES||allocation.ptr()as usize%16!=0{return Err(error("phase arena has no actual owning allocation"));}
        let mut raw=vec![0;BYTES];raw[EPOCH..EPOCH+4].copy_from_slice(&1u32.to_le_bytes());
        if allocation.write(0,&raw).is_err(){abort("cold arena upload completion is unknown");}
        let base=allocation.ptr()as usize;Ok(Arc::new(Self{allocation:Mutex::new(allocation),owner,context,base}))
    }
    fn check(&self)->Result<()>{
        let allocation=self.allocation.lock().map_err(|_|error("actual arena owner poisoned"))?;
        if !allocation.owns_device_storage()||allocation.device()!=self.owner||allocation.bytes()!=BYTES||allocation.ptr()as usize!=self.base{return Err(error("actual arena allocation identity or extent changed"));}Ok(())
    }
    fn view(self:&Arc<Self>,offset:usize,bytes:usize)->Result<DeviceBuf>{
        self.check()?;
        if offset.checked_add(bytes).is_none_or(|end|end>BYTES)||bytes==0{return Err(error("phase view exceeds its real complete arena"));}
        // SAFETY: this is the real original allocation, not an address-only credit.
        Ok(unsafe{DeviceBuf::from_retained_owner((self.base+offset)as *mut c_void,bytes,self.owner,Arc::clone(self))})
    }
}
pub(crate) struct PeerPart{arena:Arc<Arena>}
#[derive(Clone)]
pub(crate) struct Peers{arenas:Arc<[Arc<Arena>;8]>}
impl Peers{
    pub(crate) fn new(mut parts:Vec<PeerPart>)->Result<Self>{
        if parts.len()!=8{return Err(error("phase peer set requires all eight actual allocations"));}
        parts.sort_by_key(|p|p.arena.owner);
        for(rank,part)in parts.iter().enumerate(){
            part.arena.check()?;
            if part.arena.owner!=rank as i32||part.arena.context==0||part.arena.base==0||part.arena.base%16!=0||part.arena.base.checked_add(BYTES).is_none(){return Err(error("phase peer allocation owner, alignment or extent mismatch"));}
            for other in &parts[..rank]{if part.arena.base<other.arena.base+BYTES&&other.arena.base<part.arena.base+BYTES{return Err(error("actual phase peer allocations alias"));}}
        }
        let arrays=parts.into_iter().map(|p|p.arena).collect::<Vec<_>>().try_into().map_err(|_|error("complete phase peer cardinality changed"))?;
        Ok(Self{arenas:Arc::new(arrays)})
    }
    fn admit_on(&self,own:&Arc<Arena>)->Result<()>{
        if !(0..8).contains(&own.owner)||!Arc::ptr_eq(own,&self.arenas[own.owner as usize]){return Err(error("local phase and peer set do not share the same actual allocation"));}
        for(rank,arena)in self.arenas.iter().enumerate(){
            arena.check()?;
            if rank!=own.owner as usize{
                if !kernel(mimo26f_kernels::can_access_peer(own.owner,rank as i32))?{return Err(error("phase requires actual all-pairs peer access"));}
                kernel(mimo26f_kernels::enable_peer_access(rank as i32))?;
            }
        }Ok(())
    }
}
/// All fields retain the same actual arena; no additional device or pinned allocation.
pub(crate) struct Cold{arena:Arc<Arena>,status:DeviceBuf,epoch:DeviceBuf,result:DeviceBuf,library:Library}
pub(crate) struct Program{cold:Cold,peers:Peers,params:Params}
impl Cold{
    pub(crate) fn new(library:Library)->Result<(Self,PeerPart)>{
        library.admit()?;let arena=Arena::new(library.device,library.context)?;
        let status=arena.view(STATUS,4)?;let epoch=arena.view(EPOCH,4)?;let result=arena.view(OUTPUT,H)?;
        let part=PeerPart{arena:Arc::clone(&arena)};Ok((Self{arena,status,epoch,result,library},part))
    }
    pub(crate) fn attach(self,peers:Peers)->Result<Program>{
        self.library.admit()?;peers.admit_on(&self.arena)?;
        let base=self.arena.base;let params=Params{inputs:std::array::from_fn(|rank|(peers.arenas[rank].base+INPUT)as *mut c_void),
            signals:std::array::from_fn(|rank|(peers.arenas[rank].base+SIGNALS)as *mut u32),a:(base+A)as *const c_void,b:(base+B)as *const c_void,
            output:(base+OUTPUT)as *mut c_void,epoch:(base+EPOCH)as *mut u32,status:(base+STATUS)as *mut u32,
            timeout_cycles:2_000_000_000,row_bytes:H as u32,rank:self.arena.owner,skipped_rank:-1,reserved:0};
        let code=unsafe{(self.library.validate)(&params)};if code!=0{return Err(error(format!("original complete phase geometry rejected with {code}")));}
        Ok(Program{cold:self,peers,params})
    }
}
impl Program{
    pub(crate) fn status(&self)->&DeviceBuf{&self.cold.status}
    pub(crate) fn result(&self)->&DeviceBuf{&self.cold.result}
    pub(crate) fn result_mut(&mut self)->&mut DeviceBuf{&mut self.cold.result}
    fn enqueue(&self,frame:i32,operation:i32)->mimo26f_kernels::Result<()>{
        let code=unsafe{(self.cold.library.enqueue)(&self.params,self.cold.library.stream.as_raw(),frame,operation)};
        if code!=0{return Err(mimo26f_kernels::Error(Box::leak(format!("original phase split frame={frame} operation={operation} returned {code}").into_boxed_str())));}Ok(())
    }
    /// # Safety
    /// Keep this exact Program, all eight true peer arenas, actual shared stream
    /// and phase DLL alive until the future root and every source graph retire.
    pub(crate) unsafe fn capture_boundaries(&self)->Result<[RetainedGraph;6]>{
        self.cold.library.admit()?;
        let mut sources=Vec::with_capacity(6);
        for index in 0..6{
            let frame=index/2;
            let source=unsafe{kernel(RetainedGraph::capture_on_traced(Rc::clone(&self.cold.library.stream),||{
                if index%2==0{self.enqueue(frame,0)?;self.enqueue(frame,1)}else{self.enqueue(frame,2)}
            }))?};
            let count=if index%2==0{2}else{1};
            if source.captured_topology()!=Some([count,count,0]){return Err(error("phase source no longer contains only the original producer and boundary kernels"));}
            sources.push(source);
        }
        sources.try_into().map_err(|_|error("phase source inventory changed"))
    }
    /// # Safety
    /// The actual root stream has drained all accepted readers and writers.
    pub(crate) unsafe fn observe_after_drain(&self,expected_after:u32)->Result<()>{
        self.cold.library.admit()?;let mut status=[0;4];let mut epoch=[0;4];
        kernel(self.cold.status.read(0,&mut status))?;kernel(self.cold.epoch.read(0,&mut epoch))?;
        let status=u32::from_le_bytes(status);let actual=u32::from_le_bytes(epoch);
        if status!=0||actual!=expected_after{return Err(error(format!("original phase status={status} epoch={actual} expected={expected_after}")));}Ok(())
    }
    pub(crate) fn requested_bytes(&self)->usize{BYTES}
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]
    fn actual_phase_abi_matches_the_original_qualified_192_byte_struct(){
        assert_eq!(std::mem::size_of::<Params>(),192);assert_eq!(std::mem::offset_of!(Params,a),128);assert_eq!(std::mem::offset_of!(Params,epoch),152);assert_eq!(std::mem::offset_of!(Params,timeout_cycles),168);assert_eq!(std::mem::offset_of!(Params,rank),180);
    }
    #[test]
    fn single_arena_covers_every_original_disjoint_span_without_extra_device_bytes(){
        let spans=[(INPUT,H,16),(A,H,16),(B,H,16),(OUTPUT,3*8*H,16),(SIGNALS,64,4),(EPOCH,4,4),(STATUS,4,4)];
        let mut end=0;for(begin,bytes,alignment)in spans{assert_eq!(begin,end);assert_eq!(begin%alignment,0);end+=bytes;}assert_eq!(end,BYTES);assert_eq!(BYTES,663624);assert!(OUTPUT+H<=SIGNALS);
    }
    #[test]
    fn peer_owners_are_send_sync_but_actual_cold_program_stays_on_its_actor(){
        fn share<T:Send+Sync>(){}share::<Peers>();share::<PeerPart>();
        trait AmbiguousIfSend<A>{fn marker(){}}impl<T:?Sized>AmbiguousIfSend<()>for T{}impl<T:?Sized+Send>AmbiguousIfSend<u8>for T{}
        let _=<Program as AmbiguousIfSend<_>>::marker;let _=<Cold as AmbiguousIfSend<_>>::marker;
    }
    #[test]
    fn declarations_cannot_open_the_phase_library_or_fabricate_a_peer_set(){
        assert!(Peers::new(Vec::new()).is_err());if mimo26f_kernels::is_stub_build(){assert!(Library::new(Path::new("/not-loaded"),Rc::new(Stream::per_thread())).is_err());}
    }
}

impl Program{
    pub(crate) fn epoch(&self)->&DeviceBuf{&self.cold.epoch}
    /// # Safety
    /// The actual enclosing Root owns the snapshot sources through retirement.
    pub(crate) unsafe fn capture_boundaries_with_snapshot(&self,snapshot:&crate::r4_local_snapshot::Snapshot)->Result<[RetainedGraph;6]>{
        self.cold.library.admit()?;let mut sources=Vec::with_capacity(6);
        for index in 0..6{
            let frame=index/2;
            let source=if index==5{
                let stream=Rc::clone(&self.cold.library.stream);
                let source=unsafe{kernel(RetainedGraph::capture_on(Rc::clone(&stream),||{
                    self.enqueue(frame,2)?;
                    snapshot.enqueue(&stream).map_err(|e|mimo26f_kernels::Error(Box::leak(e.to_string().into_boxed_str())))
                }))?};snapshot.inspect_source(&source)?;source
            }else{
                let source=unsafe{kernel(RetainedGraph::capture_on_traced(Rc::clone(&self.cold.library.stream),||{
                    if index%2==0{self.enqueue(frame,0)?;self.enqueue(frame,1)}else{self.enqueue(frame,2)}
                }))?};let count=if index%2==0{2}else{1};if source.captured_topology()!=Some([count,count,0]){return Err(error("phase source no longer contains only the original producer and boundary kernels"));}source
            };sources.push(source);
        }sources.try_into().map_err(|_|error("phase source inventory changed"))
    }
    /// # Safety
    /// Status and epoch were copied from these original cells after actual Root completion.
    pub(crate) unsafe fn observe_completed_snapshot(&self,expected_after:u32,status:u32,actual:u32)->Result<()>{
        self.cold.library.admit()?;
        if status!=0||actual!=expected_after{return Err(error(format!("original phase status={status} epoch={actual} expected={expected_after}")));}Ok(())
    }
}
