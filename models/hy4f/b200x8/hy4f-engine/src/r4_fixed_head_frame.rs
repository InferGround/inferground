//! TRT reserved typed views, gated by the original actual eager pass drain.
use super::*;
const FLAG:&str="HY4F_R4_FIXED_HEAD_FRAME";
pub(crate) fn requested()->Result<bool> {
    match std::env::var(FLAG) {Ok(s)=>mode(Some(&s)),Err(std::env::VarError::NotPresent)=>Ok(false),Err(_)=>Err(error("fixed head flag must be Unicode 0 or 1"))}
}
pub(crate) fn admit(enabled:bool,index:bool,width:u32,vocab:u32)->Result<()> {
    if enabled&&(!index||width!=6144||vocab!=crate::hy4f_contract::VOCAB as u32) {return Err(error("fixed head requires the qualified immutable index and exact hidden/vocabulary geometry"));}
    Ok(())
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) enum Field {Hidden,Norm,Logits}
impl Field {
    fn index(self)->usize {match self {Self::Hidden=>0,Self::Norm=>1,Self::Logits=>2}}
}
#[derive(Clone,Debug,Default,PartialEq,Eq)]
struct Role {last_forward:u64,id:u64,live:bool,views:u64,drops:u64}
#[derive(Clone,Debug,PartialEq,Eq)]
pub(super) struct State {
    pub(super) enabled:bool,forward:u64,position:u32,completed:u64,body_success:bool,poisoned:bool,
    roles:[Role;3],begins:u64,completions:u64,failures:u64,
}
impl State {
    pub fn new(enabled:bool)->Self {Self{enabled,forward:0,position:0,completed:0,body_success:false,poisoned:false,roles:Default::default(),begins:0,completions:0,failures:0}}
    fn begin(&mut self,forward:u64,position:u32)->Result<()> {
        if !self.enabled||self.poisoned||forward==0||forward<=self.forward||position>=128
            ||self.completed!=self.forward||self.roles[0].live||self.roles[1].live
            ||self.begins==u64::MAX {return Err(error("fixed head new forward requires the actual prior pass completion and hidden Drop"));}
        self.forward=forward;self.position=position;self.body_success=false;self.begins+=1;Ok(())
    }
    fn borrow(&mut self,field:Field,forward:u64,position:u32,bytes:usize)->Result<u64> {
        let index=field.index();let role=&mut self.roles[index];
        if !self.enabled||self.poisoned||forward==0||forward!=self.forward||position!=self.position
            ||self.completed>=forward||bytes!=SIZES[index+4]||role.live||role.last_forward>=forward
            ||role.last_forward>self.completed||role.id==u64::MAX||role.views==u64::MAX {
            return Err(error("fixed head duplicate, live, undrained or foreign physical view"));
        }
        role.id+=1;role.views+=1;role.last_forward=forward;role.live=true;Ok(role.id)
    }
    fn release(&mut self,field:Field,id:u64)->Result<()> {
        let role=&mut self.roles[field.index()];
        if !role.live||role.id!=id||role.drops==u64::MAX {return Err(error("fixed head stale or duplicate actual view Drop"));}
        role.live=false;role.drops+=1;Ok(())
    }
    fn success(&mut self)->Result<()> {
        if !self.enabled||self.poisoned||self.forward==0||self.completed==self.forward||self.body_success
            ||self.roles.iter().any(|r|r.last_forward!=self.forward)
            ||!self.roles[0].live||self.roles[1].live||!self.roles[2].live {
            return Err(error("fixed head semantic success lacks the actual original consumers"));
        }
        self.body_success=true;Ok(())
    }
    fn after_actual_drain(&mut self)->Result<()> {
        if !self.enabled||self.forward==self.completed {return Ok(());}
        if self.completions==u64::MAX||(!self.body_success&&self.failures==u64::MAX) {
            return Err(error("fixed head actual completion counter overflow"));
        }
        self.completed=self.forward;self.completions+=1;
        if !self.body_success {self.poisoned=true;self.failures+=1;}
        Ok(())
    }
    pub(super) fn live(&self)->usize {self.roles.iter().filter(|r|r.live).count()}
}
struct Reader {root:Arc<Root>,field:Field,id:u64}
impl Drop for Reader {
    fn drop(&mut self) {
        if !self.root.role.on_owner_thread() {fatal("fixed head view dropped on a foreign thread");}
        if self.root.head.lock().unwrap_or_else(|_|fatal("fixed head Drop state poisoned")).release(self.field,self.id).is_err() {
            fatal("fixed head actual Drop credit mismatch");
        }
    }
}
impl Frame {
    pub(crate) fn fixed_head_enabled(&self)->bool {self.root.head.lock().unwrap_or_else(|_|fatal("fixed head metadata poisoned")).enabled}
    pub(crate) fn begin_fixed_head(&self,stream:&Stream,forward:u64,position:u32)->Result<()> {
        self.root.role.check(stream)?;
        self.root.head.lock().map_err(|_|error("fixed head begin state poisoned"))?.begin(forward,position)
    }
    /// # Safety
    /// Use only the declared field on this actual stream and keep this Frame
    /// control owner alive while holding its stream mutex. Do not retain raw
    /// pointers, use another stream, or retain aliases past the original pass
    /// drain. The last physical view may outlive the controller only when its
    /// final Drop occurs after every actual stream mutex guard has been released.
    pub(crate) unsafe fn fixed_head_view(&self,stream:&Stream,field:Field,forward:u64,position:u32,bytes:usize)->Result<DeviceBuf> {
        self.root.role.check(stream)?;
        if field!=Field::Hidden {
            let s=self.root.state.lock().map_err(|_|error("fixed head RoPE scope poisoned"))?;
            if s.poisoned||s.forward!=forward||s.position!=position||s.last_layer!=Some(77)||s.borrowed!=0 {
                return Err(error("fixed head output lacks the actual complete trunk RoPE scope"));
            }
        }
        let index=field.index()+4;
        let pointer=self.root.role.span(self.root.layout.offsets[index],bytes)?;
        let id=self.root.head.lock().map_err(|_|error("fixed head view state poisoned"))?.borrow(field,forward,position,bytes)?;
        let reader=Arc::new(Reader{root:Arc::clone(&self.root),field,id});
        Ok(unsafe{DeviceBuf::from_retained_owner(pointer,bytes,self.root.role.device(),reader)})
    }
    pub(crate) fn fixed_head_success(&self)->Result<()> {
        self.root.head.lock().map_err(|_|error("fixed head success state poisoned"))?.success()
    }
    /// # Safety
    /// The original owned eager exit must have successfully drained this exact
    /// physical stream with all participating engine and data owners still live.
    /// A CPU acknowledgement alone is never evidence of device completion.
    pub(crate) unsafe fn fixed_head_after_actual_drain(&self,stream:&Stream)->Result<()> {
        self.root.role.check(stream)?;
        self.root.head.lock().map_err(|_|error("fixed head actual drain state poisoned"))?.after_actual_drain()
    }
    pub(crate) fn fixed_head_metrics(&self)->serde_json::Value {
        let s=self.root.head.lock().unwrap_or_else(|_|fatal("fixed head metrics poisoned"));
        if !s.enabled {return serde_json::json!({"enabled":false});}
        let roles:Vec<_>=s.roles.iter().enumerate().map(|(i,r)|serde_json::json!({"role":(["hidden","norm","logits"][i]),"field":i+4,"bytes":SIZES[i+4],"last_forward":r.last_forward,"views":r.views,"actual_view_drops":r.drops,"live_views":usize::from(r.live)})).collect();
        serde_json::json!({"enabled":true,"scope":"Reserved exact F32 fields; reuse only after original actual pass completion and real view Drop",
            "new_standalone_device_bytes":0,"new_pinned_bytes":0,"fields_bytes":SIZES[4]+SIZES[5]+SIZES[6],
            "begins":s.begins,"actual_pass_completions":s.completions,"failed_passes":s.failures,
            "last_forward":s.forward,"last_position":s.position,"completed_forward":s.completed,"poisoned":s.poisoned,
            "live_views":s.live(),"roles":roles,"explicit_fixed_head_state_bytes":std::mem::size_of::<State>(),"explicit_fixed_head_reader_bytes":std::mem::size_of::<Reader>()})
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_geometry_and_flag_are_closed() {
        assert!(!mode(None).unwrap());assert!(!mode(Some("0")).unwrap());assert!(mode(Some("1")).unwrap());
        for value in ["","yes","2"," 1","+1"] {assert!(mode(Some(value)).is_err());}
        admit(true,true,6144,crate::hy4f_contract::VOCAB as u32).unwrap();admit(false,false,1,1).unwrap();
        for (index,width,vocab) in [(false,6144,crate::hy4f_contract::VOCAB as u32),(true,6143,crate::hy4f_contract::VOCAB as u32),(true,6144,crate::hy4f_contract::VOCAB as u32-1)] {assert!(admit(true,index,width,vocab).is_err());}
    }
    fn borrow(s:&mut State,field:Field)->u64 {s.borrow(field,s.forward,s.position,SIZES[field.index()+4]).unwrap()}
    #[test]
    fn all_roles_need_both_real_drop_and_original_pass_completion() {
        for rows in [3,32,64] {for owner in 0..8u64 {
            let mut s=State::new(true);let mut previous=None;
            for step in 0..45u64 {
                let forward=owner*1000+step+2;s.begin(forward,rows+step as u32%15).unwrap();
                let hidden=borrow(&mut s,Field::Hidden);
                let old=s.clone();assert!(s.borrow(Field::Hidden,forward,s.position,SIZES[4]).is_err());assert_eq!(s,old);
                let norm=borrow(&mut s,Field::Norm);s.release(Field::Norm,norm).unwrap();
                let old=s.clone();assert!(s.borrow(Field::Norm,forward,s.position,SIZES[5]).is_err());assert_eq!(s,old);
                if let Some(out)=previous.take(){s.release(Field::Logits,out).unwrap();}
                let out=borrow(&mut s,Field::Logits);s.success().unwrap();
                let old=s.clone();assert!(s.begin(forward+1,1).is_err());assert_eq!(s,old);
                s.release(Field::Hidden,hidden).unwrap();
                let old=s.clone();assert!(s.begin(forward+1,1).is_err());assert_eq!(s,old);
                s.after_actual_drain().unwrap();previous=Some(out);
            }
            s.release(Field::Logits,previous.unwrap()).unwrap();assert_eq!(s.live(),0);assert_eq!(s.completions,45);
            for role in &s.roles {assert_eq!(role.views,45);assert_eq!(role.drops,45);}
        }}
    }
    #[test]
    fn live_hidden_prevents_a_new_pass_even_after_completion() {
        let mut s=State::new(true);s.begin(2,3).unwrap();let hidden=borrow(&mut s,Field::Hidden);
        let norm=borrow(&mut s,Field::Norm);s.release(Field::Norm,norm).unwrap();let out=borrow(&mut s,Field::Logits);s.success().unwrap();s.after_actual_drain().unwrap();
        let old=s.clone();assert!(s.begin(3,4).is_err());assert_eq!(s,old);s.release(Field::Hidden,hidden).unwrap();s.begin(3,4).unwrap();
        let old=s.clone();assert!(s.borrow(Field::Logits,3,4,SIZES[6]).is_err());assert_eq!(s,old);s.release(Field::Logits,out).unwrap();borrow(&mut s,Field::Logits);
    }
    #[test]
    fn errors_and_original_panic_paths_poison_only_after_actual_drain() {
        for panic in [false,true] {
            let mut s=State::new(true);s.begin(2,3).unwrap();let id=borrow(&mut s,Field::Hidden);
            if panic {let result=std::panic::catch_unwind(||std::panic::panic_any(0x5a17u32));assert_eq!(*result.unwrap_err().downcast::<u32>().unwrap(),0x5a17);}
            assert!(!s.poisoned);s.after_actual_drain().unwrap();assert!(s.poisoned);assert_eq!(s.failures,1);s.release(Field::Hidden,id).unwrap();assert!(s.begin(3,4).is_err());
        }
    }
    #[test]
    fn wrong_scope_extent_credit_and_overflow_refuse_without_mutation() {
        let mut s=State::new(true);s.begin(2,3).unwrap();
        for (forward,position,bytes) in [(0,3,SIZES[4]),(1,3,SIZES[4]),(3,3,SIZES[4]),(2,4,SIZES[4]),(2,3,0),(2,3,SIZES[4]-1),(2,3,SIZES[4]+1),(2,3,usize::MAX)] {
            let old=s.clone();assert!(s.borrow(Field::Hidden,forward,position,bytes).is_err());assert_eq!(s,old);
        }
        let old=s.clone();assert!(s.success().is_err());assert_eq!(s,old);
        let hidden=borrow(&mut s,Field::Hidden);let old=s.clone();assert!(s.release(Field::Hidden,hidden+1).is_err());assert!(s.release(Field::Norm,hidden).is_err());assert_eq!(s,old);
        s.release(Field::Hidden,hidden).unwrap();assert!(s.release(Field::Hidden,hidden).is_err());
        let mut disabled=State::new(false);assert!(disabled.begin(2,3).is_err());
        for position in [128,u32::MAX] {assert!(State::new(true).begin(2,position).is_err());}
        let mut overflow=State::new(true);overflow.begins=u64::MAX;assert!(overflow.begin(2,3).is_err());
        let mut overflow=State::new(true);overflow.begin(2,3).unwrap();overflow.roles[0].id=u64::MAX;assert!(overflow.borrow(Field::Hidden,2,3,SIZES[4]).is_err());
    }
}
