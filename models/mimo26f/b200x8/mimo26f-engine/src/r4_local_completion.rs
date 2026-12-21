//! Explicit state for one actual completion and a separately completed publication.
use crate::{Error,Result};
const FLAG:&str="IG_MIMO26F_R4_LOCAL_COMPLETION_SNAPSHOT";
fn error(text:&str)->Error{Error::new(format!("local completion: {text}"))}
pub(crate) fn policy(value:Option<&str>,root:bool)->Result<bool>{
    match value {
        None|Some("0")=>Ok(false),Some("1")if root=>Ok(true),
        Some("1")=>Err(error("snapshot observation requires the actual local MoE root")),
        _=>Err(error("IG_MIMO26F_R4_LOCAL_COMPLETION_SNAPSHOT must be 0 or 1")),
    }
}
pub(crate) fn requested_for(root:bool)->Result<bool>{
    match std::env::var(FLAG){
        Ok(value)=>policy(Some(&value),root),Err(std::env::VarError::NotPresent)=>policy(None,root),
        Err(_)=>Err(error("IG_MIMO26F_R4_LOCAL_COMPLETION_SNAPSHOT must be Unicode 0 or 1")),
    }
}
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
pub(crate) enum Flow{Idle,Staged,Pending,Completed,Publishing,Poisoned}
impl Flow{
    fn advance(&mut self,expected:Self,next:Self)->Result<()>{
        if *self!=expected{return Err(error("actual staging, launch, completion or publication order changed"));}
        *self=next;Ok(())
    }
    pub(crate) fn idle(&self)->Result<()>{if *self==Self::Idle{Ok(())}else{Err(error("actual owner is not known idle"))}}
    pub(crate) fn stage(&mut self)->Result<()>{self.advance(Self::Idle,Self::Staged)}
    pub(crate) fn can_launch(&self)->Result<()>{if *self==Self::Staged{Ok(())}else{Err(error("actual launch has no staged input"))}}
    pub(crate) fn launched(&mut self)->Result<()>{self.advance(Self::Staged,Self::Pending)}
    pub(crate) fn can_complete(&self)->Result<()>{if *self==Self::Pending{Ok(())}else{Err(error("actual completion has no accepted launch"))}}
    pub(crate) fn completed(&mut self)->Result<()>{self.advance(Self::Pending,Self::Completed)}
    pub(crate) fn publish(&mut self)->Result<()>{self.advance(Self::Completed,Self::Publishing)}
    pub(crate) fn published(&mut self)->Result<()>{self.advance(Self::Publishing,Self::Idle)}
    pub(crate) fn poison(&mut self){*self=Self::Poisoned;}
}
#[cfg(test)]
mod tests{
    use super::*;
    #[test]fn strict_snapshot_mode_preserves_default_and_requires_original_root(){
        for root in [false,true]{assert!(!policy(None,root).unwrap());assert!(!policy(Some("0"),root).unwrap());}
        assert!(policy(Some("1"),true).unwrap());assert!(policy(Some("1"),false).is_err());
        for v in ["","true","2"," 1","1 ","1\n","+1"]{assert!(policy(Some(v),true).is_err());}
    }
    #[test]fn every_success_requires_staging_actual_completion_and_publication(){
        let mut s=Flow::Idle;
        for _ in 0..100{ s.idle().unwrap();s.stage().unwrap();s.can_launch().unwrap();s.launched().unwrap();s.can_complete().unwrap();s.completed().unwrap();s.publish().unwrap();s.published().unwrap(); }
        assert_eq!(s,Flow::Idle);
    }
    #[test]fn invalid_transitions_never_change_state_and_poison_is_permanent(){
        for state in [Flow::Idle,Flow::Staged,Flow::Pending,Flow::Completed,Flow::Publishing,Flow::Poisoned]{
            for action in 0..5{
                let mut s=state;let (expected,result)=match action{0=>(Flow::Idle,s.stage()),1=>(Flow::Staged,s.launched()),2=>(Flow::Pending,s.completed()),3=>(Flow::Completed,s.publish()),_=>(Flow::Publishing,s.published())};
                if state!=expected{assert!(result.is_err());assert_eq!(s,state);}else{result.unwrap();}
            }
            let mut s=state;s.poison();assert_eq!(s,Flow::Poisoned);assert!(s.idle().is_err());assert!(s.can_launch().is_err());assert!(s.can_complete().is_err());s.poison();assert_eq!(s,Flow::Poisoned);
        }
    }
}
