//! Actual fixed slot ownership for reviewed owner-local graphs; no default caller.
//! Reuses the model-private retained-owner mechanism already used by fixed frames.
#![allow(dead_code)]
use super::{CardBufs,Error,MoeShardDevice,Result};
use mimo26f_kernels::DeviceBuf;
use std::sync::{Arc,Mutex};

const CARDS:usize=8;
const FIELDS:usize=7;
const H:usize=6144*4;
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
struct Span {address:usize,bytes:usize,device:i32,owns:bool}

fn error(message:&str)->Error {Error::new(format!("local-moe-slots: {message}"))}
fn validate(spans:&[[Span;FIELDS]],rows:usize)->Result<()> {
    if spans.len()!=CARDS||!matches!(rows,8|64){return Err(error("fixed eight-owner row geometry required"));}
    let minima=[H+96,8*(H+96),0,rows*H,8*H,0,8*4*8];
    let mut ranges=Vec::with_capacity(CARDS*FIELDS);
    for (owner,fields)in spans.iter().enumerate(){
        for (field,span)in fields.iter().enumerate(){
            // Fallback storage may be unused in the current mode, but every
            // actual allocation must still have its complete original owner.
            if span.device!=owner as i32||!span.owns||span.address==0||span.address%16!=0
                ||span.bytes==0||span.bytes<minima[field]{return Err(error("foreign, unowned, unaligned or incomplete actual field"));}
            let end=span.address.checked_add(span.bytes).ok_or_else(||error("actual slot span overflow"))?;
            ranges.push((span.address,end));
        }
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|p|p[0].1>p[1].0){return Err(error("actual complete slot allocations overlap"));}
    Ok(())
}
fn fields(slot:&CardBufs)->[&DeviceBuf;FIELDS] {
    [&slot.hidden,&slot.recv,&slot.recv_d2d,&slot.oh,&slot.comb,&slot.comb_d2d,&slot.table]
}
fn spans(slots:&[CardBufs])->Vec<[Span;FIELDS]> {
    slots.iter().map(|slot|fields(slot).map(|b|Span{address:b.ptr()as usize,bytes:b.bytes(),device:b.device(),owns:b.owns_device_storage()})).collect()
}
struct Storage {
    // Never expose a mutable or move-out access to any original actual owner.
    // Mutex conveys the existing Send-only buffers' ownership across actors.
    actual:Mutex<Vec<CardBufs>>,
    spans:Vec<[Span;FIELDS]>,
}
#[derive(Clone)]
pub(crate) struct LocalSlots {storage:Arc<Storage>,rows:usize}
#[derive(Clone,Copy)]
pub(crate) enum Field {Record,Receive,Expert,Combined}
impl Field {
    fn index(self)->usize {match self{Self::Record=>0,Self::Receive=>1,Self::Expert=>3,Self::Combined=>4}}
}
impl LocalSlots {
    /// Install strong aliases only at the reviewed cold, fully completed seam.
    ///
    /// # Safety
    /// No actor, graph, external input or returned frame may still access this
    /// round. The caller must prove all actual streams complete before calling,
    /// then retain this same owner through every peer use/replay and final drain.
    pub(crate) unsafe fn bind(round:&mut MoeShardDevice,rows:usize)->Result<Self> {
        if mimo26f_kernels::is_stub_build()||round.poisoned||round.compare||!round.peer_all {
            return Err(error("cold healthy actual peer-enabled CUDA round required"));
        }
        let actual_spans=spans(&round.bufs);validate(&actual_spans,rows)?;
        let actual=std::mem::take(&mut round.bufs);
        let owner=Self{storage:Arc::new(Storage{actual:Mutex::new(actual),spans:actual_spans}),rows};
        // from_retained_owner only constructs host views: no CUDA calls, copies,
        // allocations or fallible admissions occur after the actual move.
        round.bufs=(0..CARDS).map(|card|CardBufs{
            hidden:owner.field_view(card,0),recv:owner.field_view(card,1),recv_d2d:owner.field_view(card,2),
            oh:owner.field_view(card,3),comb:owner.field_view(card,4),comb_d2d:owner.field_view(card,5),table:owner.field_view(card,6),
        }).collect();
        Ok(owner)
    }
    fn field_view(&self,card:usize,field:usize)->DeviceBuf {
        let span=self.storage.spans[card][field];
        // SAFETY: the actual complete allocation lives inside this exact Arc;
        // only the reviewed phase owner may schedule access until final drain.
        unsafe{DeviceBuf::from_retained_owner(span.address as *mut _,span.bytes,span.device,Arc::clone(&self.storage))}
    }
    /// # Safety
    /// Schedule only the caller's admitted phase accesses, preserve the original
    /// disjoint-writer/peer-reader protocol, and drain actual readers before reuse.
    pub(crate) unsafe fn view(&self,card:usize,field:Field)->Result<DeviceBuf> {
        if card>=CARDS{return Err(error("actual peer owner outside eight cards"));}
        Ok(self.field_view(card,field.index()))
    }
    pub(crate) fn check(&self,round:&MoeShardDevice,rows:usize)->Result<()> {
        if self.rows!=rows||self.storage.spans!=spans(&round.bufs){return Err(error("original retained slot owner or complete physical binding changed"));}
        Ok(())
    }
    pub(crate) fn explicit_host_bytes(&self)->usize {
        std::mem::size_of::<Storage>()+self.storage.spans.capacity()*std::mem::size_of::<[Span;FIELDS]>()
            +CARDS*std::mem::size_of::<CardBufs>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture()->Vec<[Span;FIELDS]> {
        (0..8).map(|card|std::array::from_fn(|field|Span{address:0x100000000+(card*FIELDS+field)*(32<<20),bytes:8*H*64,device:card as i32,owns:true})).collect()
    }
    #[test]
    fn complete_original_fields_and_both_decode_capacities_are_admitted() {
        let spans=fixture();validate(&spans,8).unwrap();validate(&spans,64).unwrap();
        assert_eq!(Field::Record.index(),0);assert_eq!(Field::Receive.index(),1);assert_eq!(Field::Expert.index(),3);assert_eq!(Field::Combined.index(),4);
        // These are CPU descriptions only, never successful fake DeviceBuf owners.
        assert_eq!(spans.len()*FIELDS,56);
    }
    #[test]
    fn every_complete_field_refuses_foreign_views_alignment_alias_and_overflow() {
        let good=fixture();
        for card in 0..CARDS{for field in 0..FIELDS{for variant in 0..7{
            let mut bad=good.clone();let span=&mut bad[card][field];
            match variant{
                0=>span.owns=false,1=>span.device=(card as i32+1)%8,2=>span.address=0,
                3=>span.address+=1,4=>span.bytes=0,5=>span.address=usize::MAX-15,
                _=>span.address=good[(card+1)%CARDS][field].address,
            }
            assert!(validate(&bad,64).is_err());assert_eq!(good,fixture());
        }}}
    }
    #[test]
    fn original_record_metadata_and_route_rows_cannot_be_underreserved() {
        for (field,minimum)in [(0,H+96),(1,8*(H+96)),(3,64*H),(4,8*H),(6,256)] {
            let mut bad=fixture();bad[7][field].bytes=minimum-1;assert!(validate(&bad,64).is_err());
            bad[7][field].bytes=minimum;validate(&bad,64).unwrap();
        }
        for rows in [0,1,7,9,63,65,usize::MAX]{assert!(validate(&fixture(),rows).is_err());}
        assert!(validate(&fixture()[..7],64).is_err());
    }
    #[test]
    fn actual_storage_witness_is_send_sync_without_unsafe_traits_or_raw_constructor() {
        fn send_sync<T:Send+Sync>(){}
        send_sync::<LocalSlots>();
    }
}

impl LocalSlots {
    pub(crate) fn cold_tables(&self)->Result<crate::r4_device_protocol::ColdTables>{
        let indices=[0,1,3,4];
        let spans=std::array::from_fn(|card|std::array::from_fn(|field|{
            let span=self.storage.spans[card][indices[field]];
            crate::r4_device_protocol::Span{address:span.address,bytes:span.bytes,card:span.device as u8}
        }));
        crate::r4_device_protocol::ColdTables::new(spans,self.rows)
    }
}

impl LocalSlots {
    /// # Safety
    /// The original record and all graph readers share this exact real owner.
    pub(crate) unsafe fn weights(&self,card:usize)->Result<DeviceBuf>{
        if card>=CARDS{return Err(error("weight owner outside eight cards"));}
        let span=self.storage.spans[card][0];
        if span.bytes<H+96{return Err(error("original record weight extent changed"));}
        Ok(unsafe{DeviceBuf::from_retained_owner((span.address+H+32)as *mut _,32,span.device,Arc::clone(&self.storage))})
    }
}
