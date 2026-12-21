//! Physical weight ownership and two shared typed GEMM contexts per expert actor.
#![allow(dead_code)]
use crate::{Error,Result};
use crate::r4_device_library_ids::BANKED;
use crate::r4_qualified_library::Module;
use crate::r4_resident_bank::ResidentBank;
use mimo26f_kernels::{set_device,DeviceBuf,Stream};
use std::ffi::{c_char,c_void,CStr};
use std::path::Path;
use std::ptr::NonNull;
use std::rc::Rc;

type AtlasCreate=unsafe extern "C" fn(*mut c_void,*const *const c_void,usize,*mut *mut c_void)->i32;
type Create=unsafe extern "C" fn(i32,i32,i32,i32,i32,*mut c_void,*mut *mut c_void)->i32;
type Bind=unsafe extern "C" fn(*mut c_void,*const i32,*const i32,*const c_void,*const f32,*mut c_void,*mut c_void)->i32;
type Enqueue=unsafe extern "C" fn(*mut c_void,i32)->i32;
type Call=unsafe extern "C" fn(*mut c_void)->i32;
type Bytes=unsafe extern "C" fn(*mut c_void)->usize;
type LastError=unsafe extern "C" fn()->*const c_char;
fn error(s:impl AsRef<str>)->Error {Error::new(format!("r4-device-atlas: {}",s.as_ref()))}

struct Api {
    module:Module,atlas_create:AtlasCreate,atlas_destroy:Call,atlas_bytes:Bytes,
    create:Create,bind:Bind,enqueue:Enqueue,finish:Call,destroy:Call,bytes:Bytes,pinned:Bytes,last_error:LastError,
}
impl Api {
    fn open(directory:&Path)->Result<Rc<Self>> {
        let module=Module::open(directory,BANKED)?;
        macro_rules! sym {($s:literal,$t:ty)=>{unsafe{std::mem::transmute::<*mut c_void,$t>(module.symbol(concat!($s,"\0").as_bytes())?)}}}
        let atlas_create=sym!("mimo26f_r4_atlas_create",AtlasCreate);let atlas_destroy=sym!("mimo26f_r4_atlas_destroy",Call);let atlas_bytes=sym!("mimo26f_r4_atlas_device_bytes",Bytes);
        let create=sym!("mimo26f_r4_banked_create",Create);let bind=sym!("mimo26f_r4_banked_bind",Bind);let enqueue=sym!("mimo26f_r4_banked_enqueue",Enqueue);
        let finish=sym!("mimo26f_r4_banked_finish",Call);let destroy=sym!("mimo26f_r4_banked_destroy",Call);let bytes=sym!("mimo26f_r4_banked_bytes",Bytes);let pinned=sym!("mimo26f_r4_banked_pinned_bytes",Bytes);let last_error=sym!("mimo26f_r4_error",LastError);
        Ok(Rc::new(Self{module,atlas_create,atlas_destroy,atlas_bytes,create,bind,enqueue,finish,destroy,bytes,pinned,last_error}))
    }
    fn check(&self,status:i32)->Result<()> {
        if status==0{return Ok(());}
        let raw=unsafe{(self.last_error)()};Err(error(if raw.is_null(){"qualified C ABI failure".into()}else{unsafe{CStr::from_ptr(raw)}.to_string_lossy().into_owned()}))
    }
}

pub(crate) struct Atlas {
    raw:NonNull<c_void>,api:Rc<Api>,stream:Rc<Stream>,owner:u8,device_bytes:usize,
    // This owns the actual allocations, rather than non-owning cache views.
    _weights:ResidentBank,
}
impl Atlas {
    pub(crate) const BYTES:usize=75*32*6*8;
    pub(crate) fn new(owner:u8,directory:&Path,stream:Rc<Stream>,weights:ResidentBank)->Result<Rc<Self>> {
        if mimo26f_kernels::is_stub_build()||owner>=8||std::mem::size_of::<usize>()!=8 {return Err(error("the fixed 64-bit CUDA owner is required"));}
        set_device(i32::from(owner))?;
        let pointers:Vec<_>=weights.pointers()?.iter().map(|&p|p as *const c_void).collect();
        if pointers.len()!=75*32*6{return Err(error("complete immutable sparse trunk inventory required"));}
        let api=Api::open(directory)?;let mut raw=std::ptr::null_mut();api.check(unsafe{(api.atlas_create)(stream.as_raw(),pointers.as_ptr(),pointers.len(),&mut raw)})?;
        let raw=NonNull::new(raw).ok_or_else(||error("atlas create returned null"))?;
        let atlas=Self{raw,api,stream,owner,device_bytes:Self::BYTES,_weights:weights};
        if unsafe{(atlas.api.atlas_bytes)(raw.as_ptr())}!=Self::BYTES {return Err(error("queried atlas allocation differs from the fixed bank"));}
        Ok(Rc::new(atlas))
    }
    fn check_owner(&self)->Result<()> {
        self.api.module.check_owner()?;
        if mimo26f_kernels::host::current_device_index()!=i32::from(self.owner){return Err(error("foreign current device"));}Ok(())
    }
    pub(crate) fn bytes(&self)->usize {self.device_bytes}
    pub(crate) fn graph_identity(&self)->usize {self.raw.as_ptr() as usize}
}
impl Drop for Atlas {
    fn drop(&mut self) {
        if set_device(i32::from(self.owner)).is_err()||unsafe{(self.api.atlas_destroy)(self.raw.as_ptr())}!=0 {
            eprintln!("r4-device-atlas: final drain or bound context retirement failed; keeping physical owners live");std::process::abort();
        }
    }
}

#[derive(Clone,Copy)]
pub(crate) enum Projection {GateUp,Down}
pub(crate) struct Context {raw:NonNull<c_void>,atlas:Rc<Atlas>,projection:Projection,bound:bool}
impl Context {
    pub(crate) fn new(atlas:Rc<Atlas>,projection:Projection)->Result<Self> {
        atlas.check_owner()?;let (g,n,k)=match projection {Projection::GateUp=>(64,2048,6144),Projection::Down=>(32,6144,2048)};
        let mut raw=std::ptr::null_mut();atlas.api.check(unsafe{(atlas.api.create)(g,n,k,64,1,atlas.stream.as_raw(),&mut raw)})?;
        let raw=NonNull::new(raw).ok_or_else(||error("typed context create returned null"))?;let context=Self{raw,atlas,projection,bound:false};let (device,pinned)=context.bytes();
        if device==0||pinned==0 {return Err(error("typed context returned an empty resource ledger"));}Ok(context)
    }
    /// The caller retains all bound allocations until this context is destroyed
    /// after its last graph and final stream drain. Backend field order enforces it.
    pub(crate) unsafe fn bind(&mut self,prefix:&DeviceBuf,status:&DeviceBuf,input:&DeviceBuf,scales:&DeviceBuf,output:&mut DeviceBuf)->Result<()> {
        self.atlas.check_owner()?;
        let (n,k,planes)=match self.projection {Projection::GateUp=>(2048,6144,2),Projection::Down=>(6144,2048,1)};
        if self.bound||prefix.bytes()<33*4||status.bytes()<4||input.bytes()<64*k||scales.bytes()<64*(k/128)*4||output.bytes()<planes*64*n*2
            ||[prefix,status,input,scales,&*output].iter().any(|b|b.device()!=i32::from(self.atlas.owner)) {return Err(error("invalid typed binding owner or complete extent"));}
        self.atlas.api.check(unsafe{(self.atlas.api.bind)(self.raw.as_ptr(),prefix.ptr().cast(),status.ptr().cast(),input.ptr(),scales.ptr().cast(),output.ptr_mut(),self.atlas.raw.as_ptr())})?;self.bound=true;Ok(())
    }
    pub(crate) fn enqueue(&mut self,layer:u32)->Result<()> {
        self.atlas.check_owner()?;
        if !self.bound||!(3..78).contains(&layer){return Err(error("unbound context or invalid sparse layer"));}
        self.atlas.api.check(unsafe{(self.atlas.api.enqueue)(self.raw.as_ptr(),layer as i32)})
    }
    pub(crate) fn graph_identity(&self)->usize {self.raw.as_ptr() as usize}
    pub(crate) fn finish(&mut self)->Result<()> {
        self.atlas.check_owner()?;
        // The C ABI always drains, including graph replay without host enqueue.
        self.atlas.api.check(unsafe{(self.atlas.api.finish)(self.raw.as_ptr())})
    }
    pub(crate) fn bytes(&self)->(usize,usize) {unsafe{((self.atlas.api.bytes)(self.raw.as_ptr()),(self.atlas.api.pinned)(self.raw.as_ptr()))}}
}
impl Drop for Context {
    fn drop(&mut self) {
        if set_device(i32::from(self.atlas.owner)).is_err()||unsafe{(self.atlas.api.destroy)(self.raw.as_ptr())}!=0 {
            eprintln!("r4-device-atlas: typed context retirement failed with physical bank and stream still live");std::process::abort();
        }
    }
}

impl Context {
    /// Borrow the actual original Context error allocation through its exact C++ type.
    pub(crate) fn local_error_span<'a>(&'a self,getter:&'a crate::r4_local_control::StatusGetter)
        ->Result<crate::r4_local_control::BorrowedStatus<'a>> {
        self.atlas.check_owner()?;
        if !self.bound{return Err(error("unbound Context cannot lend its actual error allocation"));}
        // SAFETY: only this Context can access its own private original opaque handle.
        unsafe{getter.borrow_actual(self,self.raw.as_ptr(),&self.atlas.stream)}
    }
}

impl Context{
    /// # Safety
    /// The original Root completed its accepted graph and validated the actual
    /// captured copy of this Context status. All strong owners remain retained.
    pub(crate) unsafe fn finish_completed(&mut self,snapshot:&crate::r4_local_snapshot::Snapshot,index:usize,code:i32)->Result<()>{
        self.atlas.check_owner()?;
        unsafe{snapshot.finish_context_raw(self.raw.as_ptr(),index,code,self.atlas.owner)}.map_err(error)
    }
}
