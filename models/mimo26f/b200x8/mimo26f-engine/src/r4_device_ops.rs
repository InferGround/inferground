//! Qualified fixed record, stable route, raw pack and FP64 operand C ABI calls.
#![allow(dead_code)]
use crate::{Error,Result};
use crate::r4_qualified_library::{Identity,Module};
use crate::r4_device_library_ids;
use mimo26f_kernels::{set_device,DeviceBuf,Stream};
use std::ffi::{c_char,c_void,CStr};
use std::path::Path;
fn error(s:impl AsRef<str>)->Error {Error::new(format!("r4-device-ops: {}",s.as_ref()))}
type LastError=unsafe extern "C" fn()->*const c_char;
type Load=unsafe extern "C" fn()->i32;
type LoadStream=unsafe extern "C" fn(*mut c_void)->i32;
struct Library {module:Module,owner:u8}
impl Library {
    fn new(directory:&Path,identity:Identity,owner:u8)->Result<Self> {
        if owner>=8||mimo26f_kernels::is_stub_build(){return Err(error("fixed CUDA owner required"));}
        set_device(i32::from(owner))?;Ok(Self{module:Module::open(directory,identity)?,owner})
    }
    fn check_owner(&self)->Result<()> {
        self.module.check_owner()?;
        if mimo26f_kernels::host::current_device_index()!=i32::from(self.owner){return Err(error("foreign current device"));}Ok(())
    }
    fn check_buffers(&self,buffers:&[&DeviceBuf])->Result<()> {
        self.check_owner()?;
        if buffers.iter().any(|b|b.device()!=i32::from(self.owner)||b.ptr().is_null()||b.ptr() as usize%16!=0){return Err(error("buffer owner or alignment mismatch"));}Ok(())
    }
}
fn status(rc:i32,api:&str,last:Option<LastError>)->Result<()> {
    if rc==0{return Ok(());}
    let detail=last.map(|f|{let p=unsafe{f()};if p.is_null(){String::new()}else{unsafe{CStr::from_ptr(p)}.to_string_lossy().into_owned()}}).unwrap_or_default();
    Err(error(format!("{api} returned {rc}: {detail}")))
}
macro_rules! symbol {($module:expr,$name:literal,$ty:ty)=>{unsafe{std::mem::transmute::<*mut c_void,$ty>($module.symbol(concat!($name,"\0").as_bytes())?)}}}

pub(crate) struct RecordArrays {pub ids:DeviceBuf,pub masks:DeviceBuf,pub segments:DeviceBuf,pub status:DeviceBuf}
impl RecordArrays {
    pub(crate) fn new()->Result<Self> {Ok(Self{ids:DeviceBuf::alloc(256)?,masks:DeviceBuf::alloc(32)?,segments:DeviceBuf::alloc(64*48)?,status:DeviceBuf::alloc(4)?})}
    pub(crate) fn bytes(&self)->usize {self.ids.bytes()+self.masks.bytes()+self.segments.bytes()+self.status.bytes()}
}
pub(crate) struct RouteArrays {
    pub mapping:DeviceBuf,pub safe:DeviceBuf,pub status:DeviceBuf,pub sorted:DeviceBuf,
    pub experts:DeviceBuf,pub total:DeviceBuf,pub offsets:DeviceBuf,
}
impl RouteArrays {
    pub(crate) fn new(owner:u8)->Result<Self> {
        if owner>=8||mimo26f_kernels::host::current_device_index()!=i32::from(owner){return Err(error("invalid route map owner"));}
        let mut mapping=DeviceBuf::alloc(256*4)?;
        let bytes:Vec<_>=(0..256i32).flat_map(|e|if e%8==i32::from(owner){(e/8).to_le_bytes()}else{(-1i32).to_le_bytes()}).collect();mapping.write(0,&bytes)?;
        Ok(Self{mapping,safe:DeviceBuf::alloc(256)?,status:DeviceBuf::alloc(4)?,sorted:DeviceBuf::alloc(256)?,experts:DeviceBuf::alloc(256)?,total:DeviceBuf::alloc(4)?,offsets:DeviceBuf::alloc(33*4)?})
    }
    pub(crate) fn bytes(&self)->usize {self.mapping.bytes()+self.safe.bytes()+self.status.bytes()+self.sorted.bytes()+self.experts.bytes()+self.total.bytes()+self.offsets.bytes()}
}

type RecordPrepare=unsafe extern "C" fn(*const c_void,u64,u32,u32,i32,*mut c_void,*mut c_void,*mut c_void,*mut c_void,*mut c_void)->i32;
pub(crate) struct RecordKernel {library:Library,prepare:RecordPrepare}
impl RecordKernel {
    pub(crate) fn new(directory:&Path,owner:u8)->Result<Self> {
        let library=Library::new(directory,r4_device_library_ids::RECORD,owner)?;
        let load=symbol!(library.module,"mimo26f_record_load",Load);let prepare=symbol!(library.module,"mimo26f_record_prepare",RecordPrepare);status(unsafe{load()},"mimo26f_record_load",None)?;mimo26f_kernels::mimo26f::r4_device_record::cold_load_scope()?;Ok(Self{library,prepare})
    }
    /// Caller retains every input/output allocation through the enclosing stream drain.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn prepare(&self,stream:*mut c_void,receive:&DeviceBuf,epoch:u64,ordinal:u32,layer:u32,rows:usize,out:&mut RecordArrays)->Result<()> {
        self.library.check_buffers(&[receive,&out.ids,&out.masks,&out.segments,&out.status])?;
        if stream.is_null()||receive.bytes()<crate::r4_device_protocol::RECEIVE_BYTES||!matches!(rows,8|64)||!(3..78).contains(&layer)
            ||out.ids.bytes()<256||out.masks.bytes()<32||out.segments.bytes()<3072||out.status.bytes()<4 {return Err(error("record geometry exceeds the fixed protocol"));}
        status(unsafe{(self.prepare)(receive.ptr_at(8*crate::r4_device_protocol::H3_BYTES),epoch,ordinal,layer,rows as i32,out.ids.ptr_mut(),out.masks.ptr_mut(),out.segments.ptr_mut(),out.status.ptr_mut(),stream)},"mimo26f_record_prepare",None)?;
        unsafe{mimo26f_kernels::mimo26f::r4_device_record::check_scope(stream,&out.masks,&mut out.status,rows)}?;Ok(())
    }
}

type RouteLaunch=unsafe extern "C" fn(*const c_void,*const c_void,*const c_void,*mut c_void,*mut c_void,*mut c_void,*mut c_void,*mut c_void,*mut c_void,*mut c_void)->i32;
pub(crate) struct RouteKernel {library:Library,launch:RouteLaunch,last:LastError}
impl RouteKernel {
    pub(crate) fn new(directory:&Path,owner:u8,stream:&Stream)->Result<Self> {
        let library=Library::new(directory,r4_device_library_ids::ROUTE,owner)?;
        let load=symbol!(library.module,"mimo26f_r4_route_load",LoadStream);let launch=symbol!(library.module,"mimo26f_r4_route_launch",RouteLaunch);let last=symbol!(library.module,"mimo26f_r4_route_error",LastError);status(unsafe{load(stream.as_raw())},"mimo26f_r4_route_load",Some(last))?;Ok(Self{library,launch,last})
    }
    /// Keep the owning fixed metadata arrays live through the complete actor drain.
    pub(crate) unsafe fn launch(&self,stream:&Stream,input:&RecordArrays,out:&mut RouteArrays)->Result<()> {
        self.library.check_buffers(&[&input.ids,&input.masks,&out.mapping,&out.safe,&out.status,&out.sorted,&out.experts,&out.total,&out.offsets])?;
        if input.ids.bytes()<256||input.masks.bytes()<32||out.mapping.bytes()<1024||out.safe.bytes()<256||out.status.bytes()<4
            ||out.sorted.bytes()<256||out.experts.bytes()<256||out.total.bytes()<4||out.offsets.bytes()<132 {return Err(error("route metadata extent mismatch"));}
        status(unsafe{(self.launch)(input.ids.ptr(),input.masks.ptr(),out.mapping.ptr(),out.safe.ptr_mut(),out.status.ptr_mut(),out.sorted.ptr_mut(),out.experts.ptr_mut(),out.total.ptr_mut(),out.offsets.ptr_mut(),stream.as_raw())},"mimo26f_r4_route_launch",Some(self.last))
    }
}

type BridgeLaunch=unsafe extern "C" fn(*const c_void,*const c_void,*const c_void,*const c_void,*const c_void,*mut c_void,*mut c_void,*mut c_void,*mut c_void)->i32;
pub(crate) struct BridgeKernel {library:Library,launch:BridgeLaunch,last:LastError}
impl BridgeKernel {
    pub(crate) fn new(directory:&Path,owner:u8,stream:&Stream)->Result<Self> {
        let library=Library::new(directory,r4_device_library_ids::BRIDGE,owner)?;
        let load=symbol!(library.module,"mimo26f_r4_bridge_load",LoadStream);let launch=symbol!(library.module,"mimo26f_r4_bridge_launch",BridgeLaunch);let last=symbol!(library.module,"mimo26f_r4_bridge_error",LastError);status(unsafe{load(stream.as_raw())},"mimo26f_r4_bridge_load",Some(last))?;Ok(Self{library,launch,last})
    }
    /// All owning input/output buffers outlive the enclosing actor stream drain.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch(&self,stream:&Stream,source_q:&DeviceBuf,source_sf:&DeviceBuf,routes:&RouteArrays,
        output_q:&mut DeviceBuf,output_sf:&mut DeviceBuf,shapes:&mut DeviceBuf)->Result<()> {
        self.library.check_buffers(&[source_q,source_sf,&routes.sorted,&routes.status,&routes.offsets,output_q,output_sf,shapes])?;
        if source_q.bytes()<8*6144||source_sf.bytes()<8*48*4||output_q.bytes()<64*6144||output_sf.bytes()<64*48*4||shapes.bytes()<32*3*4 {
            return Err(error("raw quantized pack extent mismatch"));
        }
        status(unsafe{(self.launch)(source_q.ptr(),source_sf.ptr(),routes.sorted.ptr(),routes.status.ptr(),routes.offsets.ptr(),output_q.ptr_mut(),output_sf.ptr_mut(),shapes.ptr_mut(),stream.as_raw())},"mimo26f_r4_bridge_launch",Some(self.last))
    }
}

type Accumulate=unsafe extern "C" fn(*mut c_void,*mut f64,*const f32,*const f32,u32,usize)->i32;
pub(crate) struct WeightOperand {library:Library,accumulate:Accumulate}
impl WeightOperand {
    pub(crate) fn new(directory:&Path,owner:u8)->Result<Self> {
        let library=Library::new(directory,r4_device_library_ids::SOURCE_FTZ_OPERAND,owner)?;
        let load=symbol!(library.module,"mimo26f_gpu_weight_load",Load);let accumulate=symbol!(library.module,"mimo26f_gpu_weight_accumulate",Accumulate);status(unsafe{load()},"mimo26f_gpu_weight_load",None)?;Ok(Self{library,accumulate})
    }
    /// Preserve source, accumulator and GPU F32 weight owners until the complete
    /// payload actor fence. Submit slots in the original zero-through-seven order.
    pub(crate) unsafe fn accumulate(&self,stream:&Stream,acc:&mut DeviceBuf,source:&DeviceBuf,weights:&DeviceBuf,slot:u32)->Result<()> {
        self.library.check_buffers(&[acc,source,weights])?;
        if slot>=8||acc.bytes()<6144*8||source.bytes()<6144*4||weights.bytes()<32{return Err(error("ordered weight operand extent or slot mismatch"));}
        let a=acc.ptr() as usize;let ae=a.checked_add(6144*8).ok_or_else(||error("accumulator extent overflow"))?;
        for (input,bytes) in [(source,6144*4),(weights,32)] {
            let b=input.ptr() as usize;let be=b.checked_add(bytes).ok_or_else(||error("operand extent overflow"))?;
            if a<be&&b<ae{return Err(error("accumulator aliases a readonly operand"));}
        }
        status(unsafe{(self.accumulate)(stream.as_raw(),acc.ptr_mut().cast(),source.ptr().cast(),weights.ptr().cast(),slot,6144)},"mimo26f_gpu_weight_accumulate",None)
    }
}

/// Cold qualification configuration shared by coordinator and card factories.
pub(crate) fn route_directory()->Result<Option<std::path::PathBuf>> {
    match std::env::var("IG_MIMO26F_R4_DEVICE_ROUTE") {
        Err(std::env::VarError::NotPresent)=>return Ok(None),
        Ok(v) if v=="0"=>return Ok(None),
        Ok(v) if v=="1"=>(),
        _=>return Err(error("IG_MIMO26F_R4_DEVICE_ROUTE must be 0 or 1")),
    }
    let grouped=crate::r4_grouped_moe::Config::from_env()?.ok_or_else(||error("device route requires the prepared grouped backend"))?;
    if std::env::var("IG_MIMO26F_R4_VECTOR_COPY").as_deref()!=Ok("1")||!matches!(crate::r4_prefill_state::mode_rows()?,3|32|64) {
        return Err(error("device route requires parallel copy and prepared matrix prefill capacity"));
    }
    let directory=std::env::var_os("IG_MIMO26F_R4_DEVICE_ROUTE_DIRECTORY").map(std::path::PathBuf::from)
        .unwrap_or_else(||grouped.library.parent().expect("absolute qualified library parent").to_owned());
    if !directory.is_absolute()||directory.components().any(|c|matches!(c,std::path::Component::ParentDir)) {
        return Err(error("device route requires an absolute immutable library directory"));
    }
    Ok(Some(directory))
}
