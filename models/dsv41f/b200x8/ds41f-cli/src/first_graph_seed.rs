//! Restore a warm-up request to its exact, same-address initial decode state.

use super::{i32_bytes, walk_decode, Buffer, DecodeCaches, Geo, Scratch, TapLayers, TapSink, Top2, Topology, Weights};
use ds41f_sys::abi::dtype;
use serde_json::{json, Value};
use std::{collections::BTreeMap, time::Instant};

struct Span {
    address: usize,
    bytes: usize,
    image: Buffer,
}

impl Span {
    fn snapshot(target: &Buffer) -> Result<Self, String> {
        let bytes = target.bytes_len();
        let address = target.address();
        if bytes == 0 || address == 0 || !target.is_device() { return Err("Graph seed span is not a live device buffer".into()); }
        let mut image = Buffer::zeros(&[bytes],dtype::U8);
        if image.address() == address { return Err("Graph seed backup aliases its target".into()); }
        image.copy_from(target,0,0,bytes)?;
        Ok(Self { address, bytes, image })
    }

    fn restore(&self, target: &mut Buffer) -> Result<(), String> {
        if target.address()!=self.address || target.bytes_len()!=self.bytes || !target.is_device() {
            return Err("Graph seed restoration would move or resize a captured input owner".into());
        }
        target.copy_from(&self.image,0,0,self.bytes)?;
        if target.read()? != self.image.read()? { return Err("Graph seed byte restoration differs from its backup".into()); }
        Ok(())
    }
}

struct SourceSeed {
    page: Span,
    pre_rope_device: Span,
    cache: Span,
    initial_transient_out: usize,
    out_row_offset: Span,
    store_slot: Span,
    rows: usize,
    positions: Vec<i32>,
    pre_rope: Vec<u8>,
    produced: usize,
    mask_row: usize,
    extra_topk: usize,
    layout: [usize; 5],
    reference_digests: [String;3],
}

struct Seed {
    position: usize,
    swa: BTreeMap<usize,Span>,
    sources: BTreeMap<usize,SourceSeed>,
}

fn refs(source: &super::SourceState) -> [String;3] {
    [&source.ref_store,&source.ref_dense,&source.ref_pre_rope].map(|b| crate::tapio::sha256_hex(b))
}

fn layout(s: &super::SourceState) -> [usize;5] {
    [s.ratio,s.page.ratio,s.page.page,s.page.num_blocks,s.page.block_stride]
}

impl Seed {
    fn take(caches: &DecodeCaches) -> Result<Self, String> {
        if caches.position!=caches.prompt_tokens || caches.extra_len.is_some() || caches.chain_take.is_some() ||
            !caches.chain_take_sources.is_empty() || caches.extra_len_from_chain || caches.swa.len()!=40 {
            return Err("Graph seed must be the original fixed 40-layer request state".into());
        }
        let swa=caches.swa.iter().map(|(&layer,s)| Ok((layer,Span::snapshot(&s.bytes)?)))
            .collect::<Result<BTreeMap<_,_>,String>>()?;
        let sources=caches.sources.iter().map(|(&layer,s)| Ok((layer,SourceSeed {
            page:Span::snapshot(&s.page.bytes)?,pre_rope_device:Span::snapshot(&s.pre_rope_device)?,
            cache:Span::snapshot(&s.compress.cache)?,initial_transient_out:s.compress.out.address(),
            out_row_offset:Span::snapshot(&s.compress.out_row_offset)?,store_slot:Span::snapshot(&s.compress.store_slot)?,
            rows:s.rows,positions:s.positions.clone(),pre_rope:s.pre_rope.clone(),produced:s.compress.produced,
            mask_row:s.compress.mask_row,extra_topk:s.compress.extra_topk,layout:layout(s),reference_digests:refs(s),
        }))).collect::<Result<BTreeMap<_,_>,String>>()?;
        if sources.is_empty() { return Err("Graph seed lacks compressor sources".into()); }
        Ok(Self {position:caches.position,swa,sources})
    }

    fn restore(self,caches: &mut DecodeCaches) -> Result<Value, String> {
        if caches.swa.len()!=self.swa.len() || caches.sources.len()!=self.sources.len() || caches.chain_take.is_some() ||
            !caches.chain_take_sources.is_empty() {
            return Err("Graph seed geometry or unreviewed candidate alias state changed during warm-up".into());
        }
        let mut bytes=0usize;
        let mut spans=0usize;
        let mut transient_out_rebound=0usize;
        let mut restore=|layer: usize,role: &str,snap: &Span,target: &mut Buffer| -> Result<(),String> {
            snap.restore(target).map_err(|e| format!("Graph seed layer {layer} role {role}: {e}; expected {} bytes at {:#x}, got {} at {:#x}",
                snap.bytes,snap.address,target.bytes_len(),target.address()))?;
            bytes=bytes.checked_add(snap.bytes).ok_or("Graph seed restore byte count overflow")?;
            spans+=1;
            Ok(())
        };
        for (layer,span) in &self.swa {
            restore(*layer,"swa",span,&mut caches.swa.get_mut(layer).ok_or("Missing SWA graph seed layer")?.bytes)?;
        }
        for (layer,seed) in &self.sources {
            let s=caches.sources.get_mut(layer).ok_or("Missing compressed graph seed layer")?;
            if layout(s)!=seed.layout || refs(s)!=seed.reference_digests {
                return Err("Warm-up changed a fixed compressed page layout or reference input".into());
            }
            // decode_compress_rows replaces this placeholder with compress.full_row,
            // covers every column before publishing it, then consumes it in the same step.
            // Its warm bytes are not part of the state inherited by the next step.
            let out=&s.compress.out;
            if !out.is_device() || out.bytes_len()!=2*super::KV_HEAD_DIM || out.address()==0 || seed.initial_transient_out==0 {
                return Err(format!("Graph seed layer {layer} has invalid transient compressor output"));
            }
            transient_out_rebound+=usize::from(out.address()!=seed.initial_transient_out);
            restore(*layer,"packed_page",&seed.page,&mut s.page.bytes)?;
            restore(*layer,"pre_rope",&seed.pre_rope_device,&mut s.pre_rope_device)?;
            restore(*layer,"compressor_ring",&seed.cache,&mut s.compress.cache)?;
            restore(*layer,"out_row_offset",&seed.out_row_offset,&mut s.compress.out_row_offset)?;
            restore(*layer,"store_slot",&seed.store_slot,&mut s.compress.store_slot)?;
            s.rows=seed.rows;
            s.positions.clone_from(&seed.positions);
            s.pre_rope.clone_from(&seed.pre_rope);
            s.compress.produced=seed.produced;
            s.compress.mask_row=seed.mask_row;
            s.compress.extra_topk=seed.extra_topk;
        }
        if let Some((value, buffer)) = &mut caches.extra_len {
            // Keep the warm metadata owner, but invalidate its host value so
            // the first read must follow the original population path.
            buffer.upload(&i32_bytes(&[0]))?;
            *value=i32::MIN;
        }
        caches.extra_len_from_chain=false;
        caches.shares.begin_step();
        caches.position=self.position;
        Ok(json!({"position":self.position,"swa_layers":self.swa.len(),"compressor_sources":self.sources.len(),
            "device_spans":spans,"device_bytes":bytes,"all_restored_bytes_exact":true,"all_device_addresses_retained":true,
            "transient_compressor_out":{"role":"compress.full_row","excluded_sources":self.sources.len(),
                "warm_rebound_sources":transient_out_rebound,"fully_overwritten_before_each_read":true}}))
    }
}

pub(super) struct WarmPlans {
    pub first: Vec<(usize,usize,u64)>,
    pub second: Vec<(usize,usize,u64)>,
    pub record: Value,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn warm_restore(
    geo: &Geo,topo: &Topology,weights: &mut Weights,caches: &mut DecodeCaches,tap_layers: &TapLayers,
    prompt: &[usize],first_token: usize,owner: &crate::graphprobe::TorchModelOwner,
) -> Result<WarmPlans,String> {
    let began=Instant::now();
    let seed=Seed::take(caches)?;
    let snapshot_ms=began.elapsed().as_secs_f64()*1e3;
    let mut seq=prompt.to_vec();
    let mut next=first_token;
    let mut plans=Vec::new();
    let started=Instant::now();
    owner.warm_begin()?;
    for index in 0..2 {
        seq.push(next);
        caches.position=prompt.len()+index;
        crate::copystage::begin_pin_plan();
        crate::allocpool::step_begin(index,"decode_step");
        let mut sink=TapSink::collect();
        let mut scratch=Scratch::new();
        let region=crate::copystage::StepRegion::begin();
        let output=walk_decode(geo,topo,&seq,weights,caches,&mut sink,tap_layers,false,false,true,false,&mut scratch,None)?;
        crate::cudamem::device_sync()?;
        next=Top2::from_row_top2(output.top2.as_ref().ok_or("Graph warm-up did not execute the real device sampler")?)?.top1;
        drop(region);
        let count=crate::copystage::end_pin_plan();
        let entries=crate::copystage::pin_plan_entries_with_calls();
        if count==0 || entries.is_empty() { return Err("Missing warm-up upload plan for first-step capture".into()); }
        plans.push(entries);
        if index==0 { owner.warm_end()?; }
    }
    let warm_ms=started.elapsed().as_secs_f64()*1e3;
    let restore_started=Instant::now();
    let seed_report=seed.restore(caches)?;
    crate::cudamem::device_sync()?;
    let mut plans=plans.into_iter();
    Ok(WarmPlans {first:plans.next().unwrap(),second:plans.next().unwrap(),record:json!({
        "discarded_warm_steps":2,"seed":seed_report,"snapshot_ms":snapshot_ms,"warm_ms":warm_ms,
        "restore_ms":restore_started.elapsed().as_secs_f64()*1e3,"counted_as_request_replays":false})})
}
