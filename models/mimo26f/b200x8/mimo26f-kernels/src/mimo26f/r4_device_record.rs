//! Lossless fixed GPU record packing for the device route producer.
use crate::{DeviceBuf, Stream};
use crate::error::{Error, Result};
use crate::host::current_device_index;
pub const H3_BYTES:usize=6144*4;
pub const HEADER_BYTES:usize=96;
pub const RECORD_BYTES:usize=H3_BYTES+HEADER_BYTES;

pub fn cold_load()->Result {
    #[cfg(not(mimo26f_no_cuda))]
    {if unsafe{mimo26f_source_record_load()}==0{Ok(())}else{Err(Error("r4-record: cold function load failed"))}}
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-record: CUDA build required"))
}

/// # Safety
/// All source and destination allocations must remain live until the producing
/// stream completes, including on a rejected or failed launch.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pack(stream:&Stream,h3:&DeviceBuf,ids:&DeviceBuf,weights:&DeviceBuf,output:&mut DeviceBuf,
    epoch:u64,ordinal:u32,layer:u32)->Result {
    validate(stream,output,layer)?;
    for (input,bytes) in [(h3,H3_BYTES),(ids,32),(weights,32)] {
        if input.device()!=output.device(){return Err(Error("r4-record: source device mismatch"));}
        super::r4_group_rows::disjoint(input.ptr() as usize,output.ptr() as usize,bytes,RECORD_BYTES,input.bytes(),output.bytes())?;
    }
    #[cfg(not(mimo26f_no_cuda))]
    {
        let status=unsafe{mimo26f_source_record_pack(stream.as_raw(),h3.ptr(),ids.ptr(),weights.ptr(),output.ptr_mut(),epoch,ordinal,layer,1)};
        if status!=0{eprintln!("r4-record: mimo26f_source_record_pack returned {status}");return Err(Error("r4-record: raw source pack launch failed"));}Ok(())
    }
    #[cfg(mimo26f_no_cuda)]
    {let _=(epoch,ordinal);Err(Error("r4-record: CUDA build required"))}
}

/// # Safety
/// Define inactive source payloads and current request fields without reading
/// any nonexistent attention contribution. Retain output until stream completion.
pub unsafe fn inactive(stream:&Stream,output:&mut DeviceBuf,epoch:u64,ordinal:u32,layer:u32)->Result {
    validate(stream,output,layer)?;
    #[cfg(not(mimo26f_no_cuda))]
    {
        let status=unsafe{mimo26f_source_record_pack(stream.as_raw(),std::ptr::null(),std::ptr::null(),std::ptr::null(),output.ptr_mut(),epoch,ordinal,layer,0)};
        if status!=0{eprintln!("r4-record: inactive mimo26f_source_record_pack returned {status}");return Err(Error("r4-record: inactive pack launch failed"));}Ok(())
    }
    #[cfg(mimo26f_no_cuda)]
    {let _=(epoch,ordinal);Err(Error("r4-record: CUDA build required"))}
}
fn validate(stream:&Stream,output:&DeviceBuf,layer:u32)->Result {
    if stream.as_raw().is_null()||!(3..78).contains(&layer)||output.device()!=current_device_index()
        ||output.bytes()<RECORD_BYTES||output.ptr() as usize%16!=0 {
        return Err(Error("r4-record: invalid fixed record owner, layer or extent"));
    }Ok(())
}
/// Load the fixed-source scope predicate before any graph capture.
pub fn cold_load_scope()->Result {
    #[cfg(not(mimo26f_no_cuda))]
    {if unsafe{mimo26f_source_scope_load()}==0{Ok(())}else{Err(Error("r4-record: cold scope load failed"))}}
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-record: CUDA build required"))
}
/// # Safety
/// Masks and status remain live until the caller's stream completes. The prior
/// record validator writes status on the same stream; this preserves its first error.
pub unsafe fn check_scope(stream:*mut core::ffi::c_void,masks:&DeviceBuf,status:&mut DeviceBuf,rows:usize)->Result {
    if stream.is_null()||!matches!(rows,8|64)||masks.bytes()<32||status.bytes()<4
        ||masks.device()!=current_device_index()||status.device()!=masks.device() {
        return Err(Error("r4-record: invalid fixed source scope geometry"));
    }
    super::r4_group_rows::disjoint(masks.ptr() as usize,status.ptr() as usize,32,4,masks.bytes(),status.bytes())?;
    #[cfg(not(mimo26f_no_cuda))]
    {
        let code=unsafe{mimo26f_source_scope_check(stream,masks.ptr().cast(),status.ptr_mut().cast(),if rows==8{1}else{255})};
        if code!=0{eprintln!("r4-record: mimo26f_source_scope_check returned {code}");return Err(Error("r4-record: scope launch failed"));}Ok(())
    }
    #[cfg(mimo26f_no_cuda)]
    Err(Error("r4-record: CUDA build required"))
}
#[cfg(not(mimo26f_no_cuda))]
extern "C" {
    fn mimo26f_source_record_load()->i32;
    fn mimo26f_source_scope_load()->i32;
    fn mimo26f_source_scope_check(stream:*mut core::ffi::c_void,masks:*const i32,status:*mut i32,expected:u32)->i32;
    fn mimo26f_source_record_pack(stream:*mut core::ffi::c_void,h3:*const core::ffi::c_void,ids:*const core::ffi::c_void,
        weights:*const core::ffi::c_void,output:*mut core::ffi::c_void,epoch:u64,ordinal:u32,layer:u32,active:i32)->i32;
}
