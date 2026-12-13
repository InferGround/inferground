//! One broadcast transaction, with all eight actual completions before frame publication.
#![allow(dead_code)]
use crate::{Error,Result};
use crate::r4_device_scope::Expected;
use crate::r4_local_control::CompletedOwner;
use std::sync::{Arc,Condvar,Mutex};
use std::time::{Duration,Instant};
#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord)]
pub(crate) enum Kind{Input,Record,Compute,Return,Finite,Missing,Host,Timeout}
#[derive(Clone,Debug)]
pub(crate) struct Failure{kind:Kind,message:String}
impl Failure{
    pub(crate) fn new(kind:Kind,message:impl Into<String>)->Self{Self{kind,message:message.into()}}
}
struct State{arrived:u8,failure:Option<(Kind,u8,String)>,released:bool,closed:bool}
struct Shared{expected:Expected,phase_after:u32,active:u8,deadline:Instant,state:Mutex<State>,changed:Condvar}
fn locked(shared:&Shared)->std::sync::MutexGuard<'_,State>{shared.state.lock().unwrap_or_else(|_|{eprintln!("local-moe-transaction: poisoned completion gate; abort with all actual owners live");std::process::abort()})}
fn remember(state:&mut State,rank:u8,failure:Failure){
    let candidate=(failure.kind,rank,failure.message);
    if state.failure.as_ref().is_none_or(|old|(candidate.0,candidate.1)<(old.0,old.1)){state.failure=Some(candidate);}
}
pub(crate) struct Round{shared:Arc<Shared>,finished:bool}
pub(crate) struct Ticket{shared:Arc<Shared>,rank:u8,arrived:bool}
pub(crate) struct Permit{completed:CompletedOwner,active:bool}
#[must_use="An incomplete actual owner set must not release GPU resources or publish a frame"]
#[derive(Debug)]
pub(crate) struct GateFailure{pub missing:u8,pub kind:Kind,pub rank:u8,pub message:String}
impl GateFailure{
    pub(crate) fn into_error(self)->Error{Error::new(format!("local MoE transaction {:?} rank={} missing=0x{:02x}: {}",self.kind,self.rank,self.missing,self.message))}
}
fn failure(state:&State,rank:u8)->GateFailure{
    let (kind,owner,message)=state.failure.clone().unwrap_or((Kind::Timeout,rank,"all-owner completion deadline".into()));
    GateFailure{missing:!state.arrived,kind,rank:owner,message}
}
impl Round{
    pub(crate) fn new(expected:Expected,phase_after:u32,timeout:Duration)->Result<(Self,[Ticket;8])>{
        let raw=expected.bytes();let rows=u32::from_le_bytes(raw[16..20].try_into().expect("fixed scope"));
        if phase_after<7||timeout.is_zero()||timeout>Duration::from_secs(120)||!matches!(rows,8|64){return Err(Error::new("invalid bounded local MoE completion transaction"));}
        let deadline=Instant::now().checked_add(timeout).ok_or_else(||Error::new("local MoE completion deadline overflow"))?;
        let shared=Arc::new(Shared{expected,phase_after,active:if rows==8{1}else{255},deadline,state:Mutex::new(State{arrived:0,failure:None,released:false,closed:false}),changed:Condvar::new()});
        let tickets=std::array::from_fn(|rank|Ticket{shared:Arc::clone(&shared),rank:rank as u8,arrived:false});
        Ok((Self{shared,finished:false},tickets))
    }
    /// Call only after the original Fanout has collected every issued worker reply.
    pub(crate) fn finish(&mut self)->Result<()>{
        if self.finished{return Err(Error::new("local MoE completion transaction cannot commit twice"));}
        self.finished=true;let mut state=locked(&self.shared);state.closed=true;
        if state.arrived!=255||state.failure.is_some()||!state.released{return Err(failure(&state,0).into_error());}Ok(())
    }
}
impl Drop for Round{
    fn drop(&mut self){
        if !self.finished{
            let mut state=locked(&self.shared);remember(&mut state,0,Failure::new(Kind::Host,"coordinator retired before committing all actual completions"));state.released=false;
            // Keep collecting all accepted owners. Cancellation never authorizes
            // freeing a peer allocation while another actual actor may still read it.
            if state.arrived==255{self.shared.changed.notify_all();}
        }
    }
}
impl Ticket{
    pub(crate) fn rank(&self)->u8{self.rank}
    pub(crate) fn vote(mut self,value:std::result::Result<CompletedOwner,Failure>)->std::result::Result<Permit,GateFailure>{
        let mut completed=None;let mut rejected=None;
        match value{
            Ok(proof)=>{
                if proof.rank()!=self.rank||proof.scope()!=self.shared.expected||proof.phase_after()!=self.shared.phase_after||!proof.on_original_thread(){rejected=Some(Failure::new(Kind::Input,"actual completion owner, scope or phase generation mismatch"));}
                else{completed=Some(proof);}
            },Err(e)=>rejected=Some(e),
        }
        let mut state=locked(&self.shared);
        if state.closed||state.arrived&(1<<self.rank)!=0{rejected=Some(Failure::new(Kind::Host,"duplicate or closed actual completion vote"));}
        if let Some(e)=rejected{remember(&mut state,self.rank,e);}
        state.arrived|=1<<self.rank;self.arrived=true;
        if state.arrived==255{state.released=state.failure.is_none();self.shared.changed.notify_all();}
        while state.arrived!=255&&!state.closed{
            let Some(remaining)=self.shared.deadline.checked_duration_since(Instant::now())else{
                state.closed=true;remember(&mut state,self.rank,Failure::new(Kind::Timeout,"bounded wait ended before all eight actual owner completions"));self.shared.changed.notify_all();break;
            };
            let waited=self.shared.changed.wait_timeout(state,remaining).unwrap_or_else(|_|{eprintln!("local-moe-transaction: completion wait poisoned; abort with all actual owners live");std::process::abort()});state=waited.0;
        }
        if state.arrived!=255||state.failure.is_some()||!state.released{return Err(failure(&state,self.rank));}
        Ok(Permit{completed:completed.expect("all successful votes have actual proofs"),active:self.shared.active&(1<<self.rank)!=0})
    }
}
impl Drop for Ticket{
    fn drop(&mut self){
        if !self.arrived{
            let mut state=locked(&self.shared);remember(&mut state,self.rank,Failure::new(Kind::Missing,"participant retired before an actual completed vote"));state.arrived|=1<<self.rank;
            if state.arrived==255{self.shared.changed.notify_all();}
        }
    }
}
impl Permit{
    pub(crate) fn active(&self)->bool{self.active}
    pub(crate) fn completed(&self)->&CompletedOwner{&self.completed}
}
/// Device publication tags advance across requests; they are not model u64 epochs.
pub(crate) struct PhaseClock{current:u32,accepted:Option<u32>,poisoned:bool}
impl PhaseClock{
    pub(crate) fn new()->Self{Self{current:1,accepted:None,poisoned:false}}
    pub(crate) fn begin(&mut self)->Result<(u32,u32)>{
        if self.poisoned||self.accepted.is_some()||self.current==0||self.current>u32::MAX-6{return Err(Error::new("poisoned, pending or wrapped local device phase clock"));}
        let next=self.current+6;self.accepted=Some(next);Ok((self.current,next))
    }
    pub(crate) fn commit(&mut self,after:u32)->Result<()>{
        if self.poisoned||self.accepted!=Some(after){self.poisoned=true;return Err(Error::new("completed local phase epoch differs from accepted device generation"));}
        self.current=after;self.accepted=None;Ok(())
    }
    pub(crate) fn poison(&mut self){self.poisoned=true;}
}
#[cfg(test)]
mod tests{
    use super::*;
    use std::sync::atomic::{AtomicUsize,Ordering};
    fn scope()->Expected{Expected::new(987654321,34,37,64).unwrap()}
    #[test]
    fn all_eight_completions_precede_every_publication_in_the_same_transaction(){
        for rows in [8,64]{
            let expected=Expected::new(123,0,3,rows).unwrap();let(mut round,tickets)=Round::new(expected,7,Duration::from_secs(2)).unwrap();
            let completed=Arc::new(AtomicUsize::new(0));
            std::thread::scope(|workers|{
                let mut handles=Vec::new();
                for ticket in tickets{let completed=Arc::clone(&completed);handles.push(workers.spawn(move||{
                    let rank=ticket.rank();completed.fetch_add(1,Ordering::SeqCst);
                    let permit=ticket.vote(Ok(CompletedOwner::synthetic_for_cpu_test(rank,expected,7))).unwrap();
                    assert_eq!(completed.load(Ordering::SeqCst),8);assert_eq!(permit.active(),rows==64||rank==0);assert_eq!(permit.completed().rank(),rank);
                }));}
                for h in handles{h.join().unwrap();}
            });round.finish().unwrap();assert!(round.finish().is_err());
        }
    }
    #[test]
    fn complete_failures_preserve_native_cause_priority_and_never_publish(){
        let(mut round,tickets)=Round::new(scope(),7,Duration::from_secs(2)).unwrap();
        std::thread::scope(|workers|{
            let handles:Vec<_>=tickets.into_iter().map(|ticket|workers.spawn(move||{
                let rank=ticket.rank();let result=match rank{2=>Err(Failure::new(Kind::Compute,"original native status 2")),0=>Err(Failure::new(Kind::Timeout,"derived peer timeout")),_=>Ok(CompletedOwner::synthetic_for_cpu_test(rank,scope(),7))};
                let error=ticket.vote(result).err().unwrap();assert_eq!(error.missing,0);assert_eq!(error.kind,Kind::Compute);assert_eq!(error.rank,2);
            })).collect();for h in handles{h.join().unwrap();}
        });assert!(round.finish().is_err());
    }
    #[test]
    fn missing_dropped_participant_is_collected_without_authorizing_other_frames(){
        let(mut round,tickets)=Round::new(scope(),7,Duration::from_secs(2)).unwrap();let mut tickets=Vec::from(tickets);drop(tickets.pop());
        std::thread::scope(|workers|{let handles:Vec<_>=tickets.into_iter().map(|ticket|workers.spawn(move||{
            let rank=ticket.rank();let error=ticket.vote(Ok(CompletedOwner::synthetic_for_cpu_test(rank,scope(),7))).err().unwrap();assert_eq!(error.kind,Kind::Missing);assert_eq!(error.rank,7);assert_eq!(error.missing,0);
        })).collect();for h in handles{h.join().unwrap();}});assert!(round.finish().is_err());
    }
    #[test]
    fn live_missing_owner_has_a_bounded_incomplete_result_and_no_permit(){
        // Rank 7 stays live and never votes, so the round can only end at its deadline. Which voters
        // arrive before the deadline is the scheduler's choice: the voter whose wait runs out closes
        // the round and reports the deadline, and a voter arriving after that is refused at once as a
        // closed vote (Host). The checks below run after every voter has joined and hold for any
        // interleaving; when every voter arrived in time, the missing set is exactly rank 7.
        let(mut round,tickets)=Round::new(scope(),7,Duration::from_millis(30)).unwrap();let mut tickets=Vec::from(tickets);let held=tickets.pop().unwrap();
        let errors:Vec<GateFailure>=std::thread::scope(|workers|{
            let handles:Vec<_>=tickets.into_iter().map(|ticket|workers.spawn(move||{
                let rank=ticket.rank();ticket.vote(Ok(CompletedOwner::synthetic_for_cpu_test(rank,scope(),7))).err().expect("no voter is permitted while an actual owner is missing")
            })).collect();
            handles.into_iter().map(|h|h.join().unwrap()).collect()
        });
        assert_eq!(errors.len(),7);
        for error in &errors{assert_ne!(error.missing&128,0,"{error:?}");assert!(matches!(error.kind,Kind::Timeout|Kind::Host),"{error:?}");}
        assert!(errors.iter().any(|e|e.kind==Kind::Timeout),"the voter that closed the round reports the deadline: {errors:?}");
        if errors.iter().all(|e|e.kind==Kind::Timeout){for error in &errors{assert_eq!(error.missing,128,"{error:?}");}}
        assert!(round.finish().is_err());drop(held);
    }
    #[test]
    fn scope_owner_and_phase_mismatches_are_rejected_for_all_workers(){
        for which in 0..3{
            let(mut round,tickets)=Round::new(scope(),7,Duration::from_secs(2)).unwrap();
            std::thread::scope(|workers|{let handles:Vec<_>=tickets.into_iter().map(|ticket|workers.spawn(move||{
                let rank=ticket.rank();let proof=if rank==3{CompletedOwner::synthetic_for_cpu_test(if which==0{4}else{rank},if which==1{Expected::new(1,34,37,64).unwrap()}else{scope()},if which==2{13}else{7})}else{CompletedOwner::synthetic_for_cpu_test(rank,scope(),7)};
                let error=ticket.vote(Ok(proof)).err().unwrap();assert_eq!(error.kind,Kind::Input);assert_eq!(error.rank,3);assert_eq!(error.missing,0);
            })).collect();for h in handles{h.join().unwrap();}});assert!(round.finish().is_err());
        }
    }
    #[test]
    fn coordinator_retirement_prevents_every_late_publication(){
        let(round,tickets)=Round::new(scope(),7,Duration::from_secs(2)).unwrap();drop(round);
        std::thread::scope(|workers|{let handles:Vec<_>=tickets.into_iter().map(|ticket|workers.spawn(move||{
            let rank=ticket.rank();let error=ticket.vote(Ok(CompletedOwner::synthetic_for_cpu_test(rank,scope(),7))).err().unwrap();assert_eq!(error.kind,Kind::Host);assert_eq!(error.missing,0);
        })).collect();for h in handles{h.join().unwrap();}});
    }
    #[test]
    fn phase_clock_never_resets_between_model_requests_or_wraps(){
        let mut clock=PhaseClock::new();for i in 0..1000{let(before,after)=clock.begin().unwrap();assert_eq!(before,1+6*i);assert_eq!(after,before+6);assert!(clock.begin().is_err());clock.commit(after).unwrap();}
        let mut clock=PhaseClock{current:u32::MAX-6,accepted:None,poisoned:false};assert_eq!(clock.begin().unwrap(),(u32::MAX-6,u32::MAX));clock.commit(u32::MAX).unwrap();assert!(clock.begin().is_err());
        let mut clock=PhaseClock::new();clock.begin().unwrap();assert!(clock.commit(13).is_err());assert!(clock.begin().is_err());
        let mut clock=PhaseClock::new();clock.poison();assert!(clock.begin().is_err());
        for timeout in [Duration::ZERO,Duration::from_secs(121)]{assert!(Round::new(scope(),7,timeout).is_err());}assert!(Round::new(scope(),0,Duration::from_secs(1)).is_err());
    }
}
