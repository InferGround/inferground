//! Fixed-pointer epoch metadata for the reviewed cross-device MoE parent.
//! This adapter retains the qualified C++ record decisions; it adds no model arithmetic.
#![allow(dead_code)]
use crate::{Error,Result};
use crate::r4_device_ops::RecordArrays;
use crate::r4_qualified_library::{Identity,Module};
use mimo26f_kernels::{DeviceBuf,Stream};
use std::ffi::c_void;
use std::path::Path;

const BYTES:usize=32;
pub(crate) type Shared=std::sync::Arc<std::sync::Mutex<Buffer>>;
const LIBRARY:Identity=Identity{file:"r135a-scope-b5403c3fead0db9cc2fe3b6b50f10ae52eed4c2fddee1339609d76fc2225ba73.so",bytes:1009688,fnv1a64:0x44c5394fa6fc5674};
fn error(message:&str)->Error{Error::new(format!("r4-device-scope: {message}"))}
pub(crate) fn mode(value:Option<&str>)->Result<bool>{
    match value{None|Some("0")=>Ok(false),Some("1")=>Ok(true),_=>Err(error("IG_MIMO26F_R4_MOE_SEGMENT_GRAPH must be 0 or 1"))}
}
pub(crate) fn requested()->Result<bool>{
    match std::env::var("IG_MIMO26F_R4_MOE_SEGMENT_GRAPH"){
        Ok(value)=>mode(Some(&value)),Err(std::env::VarError::NotPresent)=>mode(None),
        Err(_)=>Err(error("segment graph flag must be Unicode")),
    }
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) struct Expected {epoch:u64,ordinal:u32,layer:u32,rows:u32}
impl Expected {
    pub(crate) fn new(epoch:u64,ordinal:u32,layer:u32,rows:usize)->Result<Self>{
        if !(3..78).contains(&layer)||ordinal!=layer-3||!matches!(rows,8|64){
            return Err(error("layer, ordinal or fixed record row count is invalid"));
        }
        Ok(Self{epoch,ordinal,layer,rows:rows as u32})
    }
    pub(crate) fn bytes(self)->[u8;BYTES]{
        let mut bytes=[0;BYTES];bytes[..8].copy_from_slice(&self.epoch.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.ordinal.to_le_bytes());bytes[12..16].copy_from_slice(&self.layer.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.rows.to_le_bytes());bytes
    }
    pub(crate) fn layer(self)->u32{self.layer}
}
/// The actual 32-byte allocation; the containing graph root must retire first.
pub(crate) struct Buffer {buffer:DeviceBuf,owner:u8}
impl Buffer {
    pub(crate) fn new(owner:u8)->Result<Self>{
        if owner>=8||mimo26f_kernels::is_stub_build()||mimo26f_kernels::CaptureGuard::active()
            ||mimo26f_kernels::current_device_index()!=i32::from(owner){
            return Err(error("scope allocation requires a real cold current device owner"));
        }
        mimo26f_kernels::r4_segment_graph::admit_scope_device(i32::from(owner))?;
        Ok(Self{buffer:DeviceBuf::alloc(BYTES)?,owner})
    }
    pub(crate) fn buffer(&self)->&DeviceBuf{&self.buffer}
    /// # Safety
    /// The enclosing parent owns the real shared GPU0 scope and this local
    /// allocation until its actual launch stream completes. Peer access is cold-bound.
    pub(crate) unsafe fn copy_from_gpu0(&mut self,stream:&Stream,source:&Self)->Result<()> {
        if source.owner!=0||self.owner>=8{return Err(error("peer scope requires the real shared GPU0 source"));}
        unsafe{mimo26f_kernels::r4_segment_graph::copy_gpu0_scope(stream,&source.buffer,&mut self.buffer)}
            .map_err(|e|error(&e.to_string()))
    }
    /// # Safety
    /// The real parent launch stream has completed all prior readers before
    /// this update. No captured graph may read this owner until write returns.
    pub(crate) unsafe fn upload_after_actual_drain(&mut self,expected:Expected)->Result<()>{
        if mimo26f_kernels::CaptureGuard::active()||mimo26f_kernels::current_device_index()!=i32::from(self.owner){
            return Err(error("host scope update refuses capture and foreign current devices"));
        }
        let bytes=expected.bytes();
        if self.buffer.write(0,&bytes).is_err(){
            eprintln!("r4-device-scope: metadata upload completion unknown; abort with the source and physical graph owners alive");
            std::process::abort();
        }
        Ok(())
    }
}
type Load=unsafe extern "C" fn()->i32;
type Prepare=unsafe extern "C" fn(*const c_void,usize,*const c_void,usize,*mut c_void,usize,
    *mut c_void,usize,*mut c_void,usize,*mut c_void,usize,*mut c_void)->i32;
pub(crate) struct Kernel {module:Module,prepare:Prepare,owner:u8,stream:usize,context:usize}
impl Kernel {
    pub(crate) fn new(directory:&Path,owner:u8,stream:&Stream)->Result<Self>{
        if owner>=8||mimo26f_kernels::is_stub_build()||mimo26f_kernels::CaptureGuard::active()
            ||mimo26f_kernels::current_device_index()!=i32::from(owner)||stream.as_raw().is_null()
            ||stream.is_capturing().map_err(|e|error(&e.to_string()))?{
            return Err(error("scope kernel requires a cold actual actor stream"));
        }
        let context=mimo26f_kernels::host::driver_context_identity().map_err(|e|error(&e.to_string()))?;
        let module=Module::open(directory,LIBRARY)?;
        let load=unsafe{std::mem::transmute::<*mut c_void,Load>(module.symbol(b"mimo26f_device_scope_load\0")?)};
        let prepare=unsafe{std::mem::transmute::<*mut c_void,Prepare>(module.symbol(b"mimo26f_device_scope_prepare\0")?)};
        let code=unsafe{load()};if code!=0{return Err(Error::new(format!("r4-device-scope: cold function load returned {code}")));}
        Ok(Self{module,prepare,owner,stream:stream.as_raw()as usize,context})
    }
    /// # Safety
    /// Retain this actual DLL, scope allocation, receive allocation and all four
    /// output allocations through the true parent launch-stream completion.
    /// Capture-stream completion alone does not retire parent replay readers.
    pub(crate) unsafe fn enqueue(&self,stream:&Stream,receive:&DeviceBuf,expected:&Buffer,output:&mut RecordArrays)->Result<()>{
        self.module.check_owner()?;
        if mimo26f_kernels::current_device_index()!=i32::from(self.owner)||stream.as_raw()as usize!=self.stream
            ||mimo26f_kernels::host::driver_context_identity().map_err(|e|error(&e.to_string()))?!=self.context{
            return Err(error("scope kernel actor, stream or physical context changed"));
        }
        for (buffer,bytes)in [(receive,crate::r4_device_protocol::RECEIVE_BYTES),(&expected.buffer,BYTES),
            (&output.ids,256),(&output.masks,32),(&output.segments,3072),(&output.status,4)]{
            if buffer.device()!=i32::from(self.owner)||buffer.bytes()<bytes||buffer.ptr().is_null()||buffer.ptr()as usize%16!=0{
                return Err(error("scope kernel real buffer owner, extent or alignment mismatch"));
            }
        }
        let code=unsafe{(self.prepare)(receive.ptr_at(8*crate::r4_device_protocol::H3_BYTES),768,
            expected.buffer.ptr(),BYTES,output.ids.ptr_mut(),256,output.masks.ptr_mut(),32,
            output.segments.ptr_mut(),3072,output.status.ptr_mut(),4,stream.as_raw())};
        if code!=0{return Err(Error::new(format!("r4-device-scope: captured prepare returned {code}")));}Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expected_scope_covers_the_complete_u64_epoch_and_exact_32_byte_abi(){
        for epoch in [0,1,987654321,u64::MAX]{for layer in 3..78{for rows in [8,64]{
            let scope=Expected::new(epoch,layer-3,layer,rows).unwrap();let bytes=scope.bytes();
            assert_eq!(u64::from_le_bytes(bytes[..8].try_into().unwrap()),epoch);
            assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()),layer-3);
            assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()),layer);
            assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()),rows as u32);
            assert_eq!(&bytes[20..],&[0;12]);assert_eq!(scope.layer(),layer);
        }}}
        for (ordinal,layer,rows)in [(0,0,8),(0,2,8),(75,78,64),(0,37,8),(34,37,0),(34,37,7),(34,37,65),(34,37,usize::MAX)]{
            assert!(Expected::new(42,ordinal,layer,rows).is_err());
        }
    }
    #[test]
    fn graph_flag_is_explicit_and_never_relaxes_the_old_default(){
        assert!(!mode(None).unwrap());assert!(!mode(Some("0")).unwrap());assert!(mode(Some("1")).unwrap());
        for bad in ["","true","2","-1","+1"," 1"]{assert!(mode(Some(bad)).is_err());}
    }
    #[test]
    fn stub_scope_refuses_allocation_and_dll_loading_before_cuda(){
        if !mimo26f_kernels::is_stub_build(){return;}
        let before=mimo26f_kernels::test_hooks::alloc_calls();let stream=Stream::per_thread();
        for owner in [0,7,8]{assert!(Buffer::new(owner).is_err());assert!(Kernel::new(Path::new("/not-loaded"),owner,&stream).is_err());}
        assert_eq!(before,mimo26f_kernels::test_hooks::alloc_calls());
    }
}

/// A cold checked GPU0 source borrowed on the actual kernel and stream owner.
/// The containing root retains the real shared Buffer and every peer until retirement.
pub(crate) struct Gpu0Expected<'a>{kernel:&'a Kernel,stream:&'a Stream,source:&'a Buffer}
fn gpu0_expected_geometry(owner:u8,device:i32,owned:bool,bytes:usize,pointer:usize)->Result<()>{
    if owner!=0||device!=0||!owned||bytes!=BYTES||pointer==0||pointer%16!=0||pointer.checked_add(BYTES).is_none(){
        return Err(error("shared expected scope requires the complete owned aligned GPU0 allocation"));
    }
    Ok(())
}
fn actual_gpu0_expected(source:&Buffer)->Result<()>{
    gpu0_expected_geometry(source.owner,source.buffer.device(),source.buffer.owns_device_storage(),source.buffer.bytes(),source.buffer.ptr()as usize)
}
impl Kernel{
    /// Cold admission establishes real UVA/P2P before any conditional-body capture.
    pub(crate) fn bind_gpu0_expected<'a>(&'a self,stream:&'a Stream,source:&'a Buffer)->Result<Gpu0Expected<'a>>{
        if mimo26f_kernels::is_stub_build()||mimo26f_kernels::CaptureGuard::active(){return Err(error("shared scope binding requires a cold actual CUDA owner"));}
        self.module.check_owner()?;
        if stream.as_raw()as usize!=self.stream||mimo26f_kernels::current_device_index()!=i32::from(self.owner)
            ||mimo26f_kernels::host::driver_context_identity().map_err(|e|error(&e.to_string()))?!=self.context
            ||stream.is_capturing().map_err(|e|error(&e.to_string()))?{
            return Err(error("shared scope binding reached a foreign or capturing actual owner"));
        }
        actual_gpu0_expected(source)?;
        mimo26f_kernels::r4_segment_graph::admit_scope_device(i32::from(self.owner)).map_err(|e|error(&e.to_string()))?;
        if self.owner!=0{mimo26f_kernels::enable_peer_access(0).map_err(|e|error(&e.to_string()))?;}
        Ok(Gpu0Expected{kernel:self,stream,source})
    }
    /// # Safety
    /// The actual root owns this module, all local operands, the real GPU0
    /// source and every peer mapping through actual completion and retirement.
    /// GPU0 finishes scope publication before the original system phase, and
    /// no next update occurs until all eight actual readers have completed.
    pub(crate) unsafe fn enqueue_gpu0_expected(&self,stream:&Stream,receive:&DeviceBuf,expected:&Gpu0Expected<'_>,output:&mut RecordArrays)->Result<()>{
        self.module.check_owner()?;
        if !std::ptr::eq(expected.kernel,self)||!std::ptr::eq(expected.stream,stream)
            ||mimo26f_kernels::current_device_index()!=i32::from(self.owner)||stream.as_raw()as usize!=self.stream
            ||mimo26f_kernels::host::driver_context_identity().map_err(|e|error(&e.to_string()))?!=self.context{
            return Err(error("shared scope kernel lost its actual bound kernel, stream or context"));
        }
        actual_gpu0_expected(expected.source)?;
        for(buffer,bytes)in [(receive,crate::r4_device_protocol::RECEIVE_BYTES),(&output.ids,256),(&output.masks,32),(&output.segments,3072),(&output.status,4)]{
            if buffer.device()!=i32::from(self.owner)||buffer.bytes()<bytes||buffer.ptr().is_null()||buffer.ptr()as usize%16!=0{
                return Err(error("scope kernel real buffer owner, extent or alignment mismatch"));
            }
        }
        let code=unsafe{(self.prepare)(receive.ptr_at(8*crate::r4_device_protocol::H3_BYTES),768,
            expected.source.buffer.ptr(),BYTES,output.ids.ptr_mut(),256,output.masks.ptr_mut(),32,
            output.segments.ptr_mut(),3072,output.status.ptr_mut(),4,stream.as_raw())};
        if code!=0{return Err(Error::new(format!("r4-device-scope: captured prepare returned {code}")));}Ok(())
    }
}
#[cfg(test)]
mod peer_expected_tests{
    use super::*;
    #[test]
    fn shared_scope_rejects_foreign_nonowning_incomplete_and_overflowing_sources(){
        for pointer in [0x1000,0x10000,usize::MAX&!0xffff]{gpu0_expected_geometry(0,0,true,32,pointer).unwrap();}
        for owner in 1..=8{assert!(gpu0_expected_geometry(owner,0,true,32,0x1000).is_err());}
        for device in [-1,1,7,8]{assert!(gpu0_expected_geometry(0,device,true,32,0x1000).is_err());}
        assert!(gpu0_expected_geometry(0,0,false,32,0x1000).is_err());
        for bytes in [0,1,16,31,33,64,usize::MAX]{assert!(gpu0_expected_geometry(0,0,true,bytes,0x1000).is_err());}
        for pointer in [0,1,15,0x1001,usize::MAX&!15,usize::MAX]{assert!(gpu0_expected_geometry(0,0,true,32,pointer).is_err());}
    }
    #[test]
    fn shared_scope_borrows_cannot_leave_the_actual_kernel_and_stream_actor(){
        trait AmbiguousIfSend<A>{fn marker(){}}impl<T:?Sized>AmbiguousIfSend<()>for T{}impl<T:?Sized+Send>AmbiguousIfSend<u8>for T{}
        let _=<Gpu0Expected<'static>as AmbiguousIfSend<_>>::marker;
        trait AmbiguousIfSync<A>{fn marker(){}}impl<T:?Sized>AmbiguousIfSync<()>for T{}impl<T:?Sized+Sync>AmbiguousIfSync<u8>for T{}
        let _=<Gpu0Expected<'static>as AmbiguousIfSync<_>>::marker;
    }
}
