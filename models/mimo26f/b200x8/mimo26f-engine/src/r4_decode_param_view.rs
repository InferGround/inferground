//! Borrow step-invariant metadata from its real KV parameter owner across attention layers.
use crate::{Error, Result};
use mimo26f_kernels::DeviceBuf;

pub(crate) const OFFSET: usize = 8;
pub(crate) const EXTENT: usize = 4;
const FLAG: &str = "IG_MIMO26F_R4_DECODE_PARAM_VIEW";

fn mode(value: Option<&str>) -> Result<bool> {
    match value {
        None | Some("0") => Ok(false), Some("1") => Ok(true),
        _ => Err(Error::new(format!("{FLAG} must be 0 or 1"))),
    }
}
pub(crate) fn requested() -> Result<bool> {
    match std::env::var(FLAG) {
        Ok(value) => mode(Some(&value)), Err(std::env::VarError::NotPresent) => mode(None),
        Err(_) => Err(Error::new(format!("{FLAG} must be Unicode 0 or 1"))),
    }
}

pub(crate) struct ColdContext {
    pub events: bool, pub frames: bool, pub route: bool, pub history: bool, pub short: bool,
    pub rows: u32, pub max_tokens: u32, pub index_topk: u32, pub params_bytes: usize,
}
pub(crate) fn admit(c: &ColdContext) -> Result<()> {
    if !(c.events && c.frames && c.route && c.history && c.short)
        || !matches!(c.rows,3|32|64) || c.max_tokens!=128 || c.index_topk<c.max_tokens
        || c.params_bytes!=mimo26f_kernels::decode::DECODE_PARAM_BYTES {
        return Err(Error::new("decode parameter views require qualified fixed-owner frames, history, route, rows and original metadata"));
    }
    Ok(())
}
fn validate(position:u32,key_len:u32,selected:u32,source_bytes:usize) -> Result<()> {
    if source_bytes!=mimo26f_kernels::decode::DECODE_PARAM_BYTES || key_len==0 || key_len>128
        || position.checked_add(1)!=Some(key_len) || selected!=key_len {
        return Err(Error::new("valid-length view requires the original 16-byte step and all visible keys"));
    }
    Ok(())
}

/// The callback cannot retain a Rust borrow of the view or mutate its source.
/// The actual parent remains owned by the forward until its original final drain.
pub(crate) fn with_valid<T>(source:&DeviceBuf,owner:i32,position:u32,key_len:u32,selected:u32,
    callback:impl FnOnce(&DeviceBuf)->Result<T>) -> Result<T> {
    validate(position,key_len,selected,source.bytes())?;
    if mimo26f_kernels::is_stub_build() || !source.owns_device_storage() || source.is_pinned()
        || source.device()!=owner || mimo26f_kernels::CaptureGuard::active() {
        return Err(Error::new("valid-length view requires a real eager device parameter owner"));
    }
    let view=DeviceBuf::from_dev_ptr(source.ptr_at(OFFSET).cast_mut(),EXTENT);
    if view.device()!=owner || view.owns_device_storage() || view.is_pinned() {
        return Err(Error::new("valid-length view has a foreign device or ownership tag"));
    }
    callback(&view)
}

pub(crate) fn metrics(enabled:bool,calls:u64)->serde_json::Value {
    serde_json::json!({"enabled":enabled,"calls":calls,"source_bytes":16,
        "field_offset_bytes":OFFSET,"field_bytes":EXTENT,"new_device_bytes":0,"new_pinned_bytes":0,
        "scope":"Original per-step KV parameters; borrowed read-only across layers until the original pass drain"})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cold()->ColdContext {ColdContext{events:true,frames:true,route:true,history:true,short:true,rows:3,max_tokens:128,index_topk:2048,params_bytes:16}}
    #[test]
    fn default_and_cold_admission_preserve_the_qualified_domain() {
        assert!(!mode(None).unwrap());assert!(!mode(Some("0")).unwrap());assert!(mode(Some("1")).unwrap());
        for value in ["","true","2","-1","+1"," 1","1 "] {assert!(mode(Some(value)).is_err());}
        for rows in [3,32,64] {let mut c=cold();c.rows=rows;assert!(admit(&c).is_ok());}
        for i in 0..9 {let mut c=cold();match i {0=>c.events=false,1=>c.frames=false,2=>c.route=false,3=>c.history=false,4=>c.short=false,5=>c.rows=1,6=>c.max_tokens=129,7=>c.index_topk=127,_=>c.params_bytes=32};assert!(admit(&c).is_err());}
        assert_eq!(metrics(false,0)["new_device_bytes"],0);
    }
    #[test]
    fn every_qualified_step_field_is_exactly_the_old_uploaded_u32() {
        use mimo26f_kernels::decode::StepParams;
        for request in [0,1,7,u32::MAX] {for position in 0..128 {
            let visible=position+1;validate(position,visible,visible,16).unwrap();
            let raw=StepParams{request,position,valid_len:visible}.to_le_bytes();
            assert_eq!(&raw[OFFSET..OFFSET+EXTENT],&visible.to_le_bytes());
            assert_eq!(u32::from_le_bytes(raw[0..4].try_into().unwrap()),request);
            assert_eq!(u32::from_le_bytes(raw[4..8].try_into().unwrap()),position);
            assert_eq!(&raw[12..16],&[0,0,0,0]);
        }}
        for (p,k,s,b) in [(0,0,0,16),(128,129,129,16),(0,2,2,16),(1,2,1,16),(0,1,1,12),(0,1,1,20),(u32::MAX,1,1,16)] {assert!(validate(p,k,s,b).is_err());}
    }
    #[test]
    fn stub_never_enters_a_gpu_view_callback() {
        if !mimo26f_kernels::is_stub_build(){return;}
        let source=DeviceBuf::from_dev_ptr(std::ptr::null_mut(),16);let mut entered=false;
        assert!(with_valid(&source,source.device(),0,1,1,|_| {entered=true;Ok(())}).is_err());
        assert!(!entered);
    }
}
