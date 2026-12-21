//! TRT fixed shared-index backing, constant-lifted only for the original ascending domain.
use super::*;
const FLAG:&str="IG_MIMO26F_R4_ATTENTION_STATIC_INDEX";
pub(crate) fn requested()->Result<bool> {
    match std::env::var(FLAG) {Ok(s)=>mode(Some(&s)),Err(std::env::VarError::NotPresent)=>Ok(false),Err(_)=>Err(error("static index flag must be Unicode 0 or 1"))}
}
pub(super) fn initialize(image:&mut [u8],offset:usize,enabled:bool)->Result<()> {
    if image.len()!=SOURCE_BYTES || offset.checked_add(512).is_none_or(|end|end>image.len()) {return Err(error("static index cold extent refused"));}
    if enabled {for i in 0..128u32 {let start=offset+i as usize*4;image[start..start+4].copy_from_slice(&i.to_le_bytes());}}
    Ok(())
}
#[derive(Clone,Debug,PartialEq,Eq)]
pub(super) struct State {
    pub enabled:bool,issued:u64,drops:u64,active:[Option<u64>;2],last:Option<Scope>,view_bytes:u64,peak_live:u8,
}
impl State {
    pub fn new(enabled:bool)->Self {Self{enabled,issued:0,drops:0,active:[None;2],last:None,view_bytes:0,peak_live:0}}
    fn borrow(&mut self,scope:Scope,width:u32,short:bool,ascending:bool,params_ready:bool)->Result<u64> {
        if !self.enabled || !short || !ascending || !params_ready || !(0..8).contains(&scope.owner)
            || scope.forward==0 || scope.position>=128 || scope.layer>=78 || width!=scope.position+1 {
            return Err(error("static index requires the exact original ascending all-selected scope"));
        }
        if self.last.is_none() && scope.layer!=0 {return Err(error("static index first publish must be layer zero"));}
        if let Some(old)=self.last {
            if scope.owner!=old.owner || scope.forward<old.forward
                || (scope.forward==old.forward&&(scope.position!=old.position||scope.layer<=old.layer))
                || (scope.forward>old.forward&&scope.layer!=0) {return Err(error("static index duplicate or foreign generation"));}
        }
        let slot=self.active.iter().position(Option::is_none).ok_or_else(||error("two immutable physical views remain live"))?;
        let id=self.issued.checked_add(1).ok_or_else(||error("static index generation overflow"))?;
        let bytes=self.view_bytes.checked_add(u64::from(width)*4).ok_or_else(||error("static index byte counter overflow"))?;
        if self.drops==u64::MAX {return Err(error("static index Drop counter overflow"));}
        self.active[slot]=Some(id);self.issued=id;self.last=Some(scope);self.view_bytes=bytes;
        self.peak_live=self.peak_live.max(self.active.iter().filter(|x|x.is_some()).count() as u8);Ok(id)
    }
    fn release(&mut self,id:u64)->Result<()> {
        let slot=self.active.iter().position(|x|*x==Some(id)).ok_or_else(||error("static index stale or duplicate actual Drop"))?;
        let drops=self.drops.checked_add(1).ok_or_else(||error("static index Drop counter overflow"))?;
        self.active[slot]=None;self.drops=drops;Ok(())
    }
    pub fn live(&self)->usize {self.active.iter().filter(|x|x.is_some()).count()}
}
struct Reader {root:Arc<Root>,id:u64}
impl Drop for Reader {
    fn drop(&mut self) {
        if !self.root.role.on_owner_thread() {fatal("immutable index view dropped on a foreign thread");}
        if self.root.index.lock().unwrap_or_else(|_|fatal("immutable index state poisoned")).release(self.id).is_err() {fatal("immutable index physical view Drop mismatch");}
    }
}
impl Frame {
    pub(crate) fn static_index_enabled(&self)->bool {self.root.index.lock().unwrap_or_else(|_|fatal("static index metadata poisoned")).enabled}
    /// # Safety
    /// Never write through the returned immutable alias or retain its raw pointer.
    /// Queue every GPU reader on this retained physical stream, and keep all other
    /// GPU owners alive until the original pass drain completes. The actual carry
    /// must retain its original owner/forward provenance checks.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn static_index_view(&self,stream:&Stream,owner:i32,forward:u64,position:u32,layer:u16,width:u32,short:bool,ascending:bool,params_ready:bool)->Result<DeviceBuf> {
        self.root.role.check(stream)?;
        let scope=Scope{owner,forward,position,layer};
        {
            let state=self.root.state.lock().map_err(|_|error("static index RoPE scope poisoned"))?;
            if state.poisoned || state.borrowed!=0 || state.forward!=forward || state.position!=position
                || state.last_layer!=Some(layer) || state.reader_id!=state.borrow_id || owner!=self.root.role.device() {
                return Err(error("static index lacks the actual completed current RoPE scope"));
            }
        }
        let pointer=self.root.role.span(self.root.layout.offsets[7],width as usize*4)?;
        let id=self.root.index.lock().map_err(|_|error("static index owner poisoned"))?.borrow(scope,width,short,ascending,params_ready)?;
        let reader=Arc::new(Reader{root:Arc::clone(&self.root),id});
        // The field is cold-initialized and never written again. These immutable
        // aliases retain the actual Slot and stream through the private reader.
        Ok(unsafe{DeviceBuf::from_retained_owner(pointer,width as usize*4,owner,reader)})
    }
    pub(crate) fn static_index_metrics(&self)->serde_json::Value {
        let s=self.root.index.lock().unwrap_or_else(|_|fatal("static index metrics poisoned"));
        if !s.enabled {return serde_json::json!({"enabled":false});}
        serde_json::json!({"enabled":true,"scope":"Cold immutable ascending U32 index prefixes; original same-forward carry provenance retained",
            "field_bytes":512,"new_standalone_device_bytes":0,"new_pinned_bytes":0,
            "views":s.issued,"actual_view_drops":s.drops,"live_views":s.live(),"peak_live_views":s.peak_live,
            "cumulative_view_bytes":s.view_bytes,"cold_initializations":1,"hot_field_writes":0,
            "last_forward":s.last.map(|x|x.forward),"last_position":s.last.map(|x|x.position),"last_publish_layer":s.last.map(|x|x.layer),
            "explicit_static_index_state_bytes":std::mem::size_of::<State>(),"explicit_static_index_reader_bytes":std::mem::size_of::<Reader>()})
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn scope(forward:u64,position:u32,layer:u16)->Scope {Scope{owner:0,forward,position,layer}}
    #[test]
    fn all_original_ascending_prefix_bytes_and_every_other_field_remain_exact() {
        let layout=Layout::new(SOURCE_BYTES).unwrap();let original=vec![0xa5;SOURCE_BYTES];let mut image=original.clone();initialize(&mut image,layout.offsets[7],true).unwrap();
        for width in 1..=128 {let expected:Vec<u8>=(0..width as u32).flat_map(u32::to_le_bytes).collect();assert_eq!(&image[layout.offsets[7]..layout.offsets[7]+width*4],expected);}
        assert_eq!(&image[..layout.offsets[7]],&original[..layout.offsets[7]]);assert_eq!(&image[layout.offsets[7]+512..],&original[layout.offsets[7]+512..]);
        let mut disabled=original.clone();initialize(&mut disabled,layout.offsets[7],false).unwrap();assert_eq!(disabled,original);
        assert!(initialize(&mut image,SOURCE_BYTES-511,true).is_err());assert!(initialize(&mut image,usize::MAX,true).is_err());assert!(initialize(&mut image[..SOURCE_BYTES-1],layout.offsets[7],true).is_err());
    }
    #[test]
    fn only_two_actual_immutable_views_can_overlap_and_only_real_drops_remove_them() {
        let mut s=State::new(true);let a=s.borrow(scope(2,3,0),4,true,true,true).unwrap();let b=s.borrow(scope(2,3,4),4,true,true,true).unwrap();assert_eq!(s.live(),2);let old=s.clone();assert!(s.borrow(scope(2,3,8),4,true,true,true).is_err());assert_eq!(s,old);
        s.release(a).unwrap();assert_eq!(s.live(),1);assert!(s.release(a).is_err());let c=s.borrow(scope(2,3,8),4,true,true,true).unwrap();assert_eq!(s.live(),2);s.release(b).unwrap();s.release(c).unwrap();assert_eq!(s.live(),0);assert_eq!(s.drops,3);assert_eq!(s.peak_live,2);
    }
    #[test]
    fn legacy_non_all_selected_foreign_scope_and_overflow_refuse_without_mutation() {
        let good=scope(2,3,0);
        for (scope,width,short,ascending,ready) in [(good,3,true,true,true),(good,5,true,true,true),(good,4,false,true,true),(good,4,true,false,true),(good,4,true,true,false),(Scope{forward:0,..good},4,true,true,true),(Scope{position:128,..good},129,true,true,true),(Scope{owner:8,..good},4,true,true,true),(Scope{layer:78,..good},4,true,true,true)] {
            let mut s=State::new(true);let old=s.clone();assert!(s.borrow(scope,width,short,ascending,ready).is_err());assert_eq!(s,old);
        }
        let mut s=State::new(false);assert!(s.borrow(good,4,true,true,true).is_err());
        let mut s=State::new(true);let id=s.borrow(good,4,true,true,true).unwrap();s.release(id).unwrap();let old=s.clone();
        for bad in [good,scope(1,3,0),scope(2,4,4),scope(3,3,4),Scope{owner:1,..scope(3,3,0)}] {assert!(s.borrow(bad,bad.position+1,true,true,true).is_err());assert_eq!(s,old);}
        let mut overflow=State::new(true);overflow.issued=u64::MAX;assert!(overflow.borrow(good,4,true,true,true).is_err());
    }
}
