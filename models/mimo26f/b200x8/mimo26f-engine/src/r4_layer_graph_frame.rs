//! Actual fixed-input graph backing inside the original unused values Slot.
use crate::{Error,Result};
use crate::r3_workspace::{LayerGraphValues,Workspace};
use mimo26f_kernels::{DeviceBuf,Stream};
use std::sync::{Arc,Mutex};

#[path="r4_layer_graph_layout.rs"]
mod layout;
pub(crate) use layout::Field;
use layout::{GUARD_BYTES,LAYOUT_BYTES,PLACEMENTS,ROLE_BYTES};

fn error(message:&str)->Error {Error::new(format!("layer graph frame: {message}"))}
fn validate_layout(entries:&[(usize,usize)],total:usize)->Result<()> {
    if entries.len()!=35 || total!=LAYOUT_BYTES || total>ROLE_BYTES {return Err(error("exact named ABI extent required"));}
    let mut previous=0usize;
    for &(offset,bytes) in entries {
        if bytes==0 || bytes%16!=0 || offset%256!=0 || offset<previous.checked_add(GUARD_BYTES).ok_or_else(||error("guard overflow"))? {
            return Err(error("overlapping, empty or unaligned named span"));
        }
        previous=offset.checked_add(bytes).and_then(|n|n.checked_add(GUARD_BYTES)).ok_or_else(||error("span overflow"))?;
        if previous>ROLE_BYTES {return Err(error("named span escapes original values allocation"));}
    }
    if previous!=total {return Err(error("named ABI end mismatch"));}
    Ok(())
}
fn cold_image(owner:i32)->Result<Vec<u8>> {
    validate_layout(&PLACEMENTS,LAYOUT_BYTES)?;
    if !(0..8).contains(&owner) {return Err(error("actual DP owner outside eight cards"));}
    let mut image=vec![0xa5;ROLE_BYTES];
    for &(offset,bytes) in &PLACEMENTS {image[offset..offset+bytes].fill(0);}
    let index=PLACEMENTS[Field::IndexRow as usize].0;
    image[index+256..index+260].copy_from_slice(&1.0f32.to_le_bytes());
    let params=PLACEMENTS[Field::WarmParams as usize].0;
    for (index,value) in [owner as u32,0,1,1].into_iter().enumerate() {
        image[params+index*4..params+(index+1)*4].copy_from_slice(&value.to_le_bytes());
    }
    let table=PLACEMENTS[Field::WarmTable as usize].0;
    for request in 0..8 {for logical in 0..8 {
        let start=table+(request*8+logical)*4;
        image[start..start+4].copy_from_slice(&(if logical==0{0u32}else{u32::MAX}).to_le_bytes());
    }}
    let indices=PLACEMENTS[Field::WarmIndices as usize].0;
    for value in 0u32..128 {let start=indices+value as usize*4;image[start..start+4].copy_from_slice(&value.to_le_bytes());}
    Ok(image)
}
fn check_guards(image:&[u8])->Result<()> {
    if image.len()!=ROLE_BYTES {return Err(error("complete original values image required"));}
    let mut previous=0usize;
    for &(offset,bytes) in &PLACEMENTS {
        if image[previous..offset].iter().any(|&v|v!=0xa5) {return Err(error("physical guard or padding changed"));}
        previous=offset+bytes;
    }
    if image[previous..].iter().any(|&v|v!=0xa5) {return Err(error("physical suffix or unclaimed bytes changed"));}
    Ok(())
}
struct Root {values:LayerGraphValues}
pub(crate) struct Frame {root:Arc<Root>}
impl Frame {
    /// Configure before acquiring the long-lived compute-stream mutex guard.
    pub(crate) fn new(pool:&Workspace,stream:Arc<Mutex<Stream>>,history:bool,capacity:u32)->Result<Self> {
        validate_layout(&PLACEMENTS,LAYOUT_BYTES)?;
        let values=pool.claim_layer_graph_values(stream,history,capacity)?;
        let image=cold_image(values.device())?;
        values.write_cold(&image)?;
        Ok(Self{root:Arc::new(Root{values})})
    }
    /// The returned buffer retains the real Slot and stream through its parent.
    /// Retire every native graph before dropping the final retained buffer.
    pub(crate) fn native_backing(&self,stream:&Stream)->Result<DeviceBuf> {
        self.root.values.check(stream)?;
        let pointer=self.root.values.span(0,ROLE_BYTES)?;
        Ok(unsafe{DeviceBuf::from_retained_owner(pointer,ROLE_BYTES,self.root.values.device(),Arc::clone(&self.root))})
    }
    pub(crate) fn view(&self,stream:&Stream,field:Field)->Result<DeviceBuf> {
        self.root.values.check(stream)?;
        let (offset,bytes)=PLACEMENTS[field as usize];let pointer=self.root.values.span(offset,bytes)?;
        Ok(unsafe{DeviceBuf::from_retained_owner(pointer,bytes,self.root.values.device(),Arc::clone(&self.root))})
    }
    /// Native users borrow this actual event and must never destroy it.
    pub(crate) fn borrowed_event(&self,stream:&Stream)->Result<*mut std::ffi::c_void> {self.root.values.borrowed_event(stream)}
    pub(crate) fn metrics(&self)->serde_json::Value {
        serde_json::json!({"source":self.root.values.metrics(),"layout_bytes":LAYOUT_BYTES,
            "named_fields":PLACEMENTS.len(),"actual_frame_strong_owners":Arc::strong_count(&self.root),
            "new_standalone_device_bytes":0,"explicit_new_pinned_bytes":0,"new_events":0})
    }
    #[cfg(all(test,target_os="linux"))]
    fn qualification_image(&self,stream:&Stream)->Result<Vec<u8>> {self.root.values.qualification_image(stream)}
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_shared_abi_cold_image_and_independent_physical_guard_regions() {
        validate_layout(&PLACEMENTS,LAYOUT_BYTES).unwrap();
        assert_eq!(LAYOUT_BYTES,788992);assert_eq!(ROLE_BYTES,8<<20);
        for owner in 0..8 {
            let image=cold_image(owner).unwrap();check_guards(&image).unwrap();
            let row=PLACEMENTS[Field::IndexRow as usize].0;
            assert_eq!(&image[row+256..row+260],&1.0f32.to_le_bytes());
            let params=PLACEMENTS[Field::WarmParams as usize].0;
            assert_eq!(&image[params..params+4],&(owner as u32).to_le_bytes());
        }
        let image=cold_image(0).unwrap();
        for &(offset,bytes) in &PLACEMENTS {
            for index in [offset-1,offset+bytes] {
                let mut bad=image.clone();bad[index]^=1;assert!(check_guards(&bad).is_err());
            }
        }
        let mut bad=image.clone();bad[ROLE_BYTES-1]^=1;assert!(check_guards(&bad).is_err());
        assert!(check_guards(&image[..ROLE_BYTES-1]).is_err());
        for owner in [-1,8,i32::MAX] {assert!(cold_image(owner).is_err());}
    }
    #[test]
    fn layout_rejects_alias_overflow_and_unapproved_shape_before_backing_use() {
        for i in 0..PLACEMENTS.len() {
            for (offset,bytes) in [(0,PLACEMENTS[i].1),(PLACEMENTS[i].0+1,PLACEMENTS[i].1),(PLACEMENTS[i].0,0),(PLACEMENTS[i].0,PLACEMENTS[i].1+1),(usize::MAX-255,512)] {
                let mut bad=PLACEMENTS;bad[i]=(offset,bytes);assert!(validate_layout(&bad,LAYOUT_BYTES).is_err());
            }
        }
        assert!(validate_layout(&PLACEMENTS[..34],LAYOUT_BYTES).is_err());
        assert!(validate_layout(&PLACEMENTS,LAYOUT_BYTES+256).is_err());
    }
}

#[cfg(all(test, target_os = "linux", mimo26f_internal))]
#[path="r4_layer_graph_frame_device_tests.rs"]
mod device_qualification;

impl Frame {
    /// # Safety
    /// The caller must have actually drained the retained compute stream with all
    /// graph and producer parents alive. This is an observed qualification only.
    pub(crate) unsafe fn persist_guard_image(&self,stream:&Stream,directory:&std::path::Path,forward:u64,position:u32)->Result<serde_json::Value> {
        use std::io::Write;
        if !directory.is_absolute() || directory.components().any(|c|matches!(c,std::path::Component::ParentDir))
            || forward==0 || position>=128 {return Err(error("invalid actual guard image scope"));}
        self.root.values.check(stream)?;
        std::fs::create_dir_all(directory).map_err(|e|error(&e.to_string()))?;
        let metadata=std::fs::symlink_metadata(directory).map_err(|e|error(&e.to_string()))?;
        if !metadata.file_type().is_dir(){return Err(error("guard image directory must be a real directory"));}
        let backing=self.native_backing(stream)?;let mut image=vec![0;ROLE_BYTES];
        backing.read(0,&mut image).map_err(|e|error(&e.to_string()))?;
        let owner=self.root.values.device();let name=format!("owner-{owner}-forward-{forward}-position-{position}.bin");
        let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(directory.join(&name)).map_err(|e|error(&e.to_string()))?;
        file.write_all(&image).map_err(|e|error(&e.to_string()))?;
        // Persist the original full image before judging it, including a failure.
        check_guards(&image)?;
        Ok(serde_json::json!({"file":name,"bytes":ROLE_BYTES,"owner":owner,"forward":forward,"position":position,"complete_original_image":true,"physical_guards_pass":true}))
    }
}
