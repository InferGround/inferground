{
    // The entire eight-GPU visibility set is broker-owned. Each rank computes
    // on its own device; a tiny neighbor allocation tests foreign-owner
    // refusal only. No computation or reads run on that foreign allocation.
    use std::collections::BTreeMap;
    fn upload(x:&[u8])->R<DeviceBuf> { let mut b=DeviceBuf::alloc(x.len())?; b.write(0,x)?; Ok(b) }
    let mut counts:BTreeMap<&str,usize>=BTreeMap::new();
    macro_rules! refuse {
        ($name:literal,$call:expr) => {{
            if ($call).is_ok() { return Err(concat!("index negative accepted: ",$name).into()); }
            *counts.entry($name).or_default()+=1;
        }};
    }
    let shape=ProIndexGeometry { m:1,capacity:128 };
    let b=shape.bytes()?; let a=shape.aux_bytes()?;
    let q=upload(&onehot(1,8192))?;
    let k=upload(&vec![0;b[1]])?;
    let w=upload(&vec![0;b[2]])?;
    let mut scaled=DeviceBuf::alloc(b[2])?;
    let mut scores=DeviceBuf::alloc(b[3])?;
    let mut dot=DeviceBuf::alloc(b[4])?;
    let mut ids=DeviceBuf::alloc(b[5])?;
    let mut seq=DeviceBuf::alloc(4)?;
    let mut aux=DeviceBuf::alloc(a)?;
    let mut aux_idx=DeviceBuf::alloc(a)?;
    pro_index_ops::scores(&mut scores,&mut dot,&q,&k,&w,&[128],shape)?;
    let mut alias=DeviceBuf::from_dev_ptr(w.ptr() as *mut _,b[2]);
    refuse!("alias",pro_index_ops::scale_head_weights(&mut alias,&w,1));
    let mut alias=DeviceBuf::from_dev_ptr(q.ptr() as *mut _,b[3]);
    refuse!("alias",pro_index_ops::scores(&mut alias,&mut dot,&q,&k,&w,&[128],shape));
    let mut alias=DeviceBuf::from_dev_ptr(scores.ptr() as *mut _,b[5]);
    refuse!("alias",pro_index_ops::select(&mut alias,&scores,&mut seq,&mut aux,&mut aux_idx,&[128],128,shape));
    let mut short=DeviceBuf::from_dev_ptr(scaled.ptr_mut(),b[2]-1);
    refuse!("short_output",pro_index_ops::scale_head_weights(&mut short,&w,1));
    let short=DeviceBuf::from_dev_ptr(w.ptr() as *mut _,b[2]-1);
    refuse!("short_input",pro_index_ops::scale_head_weights(&mut scaled,&short,1));
    let mut short=DeviceBuf::from_dev_ptr(scores.ptr_mut(),b[3]-1);
    refuse!("short_output",pro_index_ops::scores(&mut short,&mut dot,&q,&k,&w,&[128],shape));
    let short=DeviceBuf::from_dev_ptr(q.ptr() as *mut _,b[0]-1);
    refuse!("short_input",pro_index_ops::scores(&mut scores,&mut dot,&short,&k,&w,&[128],shape));
    let mut short=DeviceBuf::from_dev_ptr(ids.ptr_mut(),b[5]-1);
    refuse!("short_output",pro_index_ops::select(&mut short,&scores,&mut seq,&mut aux,&mut aux_idx,&[128],128,shape));
    let short=DeviceBuf::from_dev_ptr(scores.ptr() as *mut _,b[3]-1);
    refuse!("short_input",pro_index_ops::select(&mut ids,&short,&mut seq,&mut aux,&mut aux_idx,&[128],128,shape));
    let short=DeviceBuf::from_dev_ptr(k.ptr() as *mut _,b[1]-1);
    refuse!("short_aux",pro_index_ops::scores(&mut scores,&mut dot,&q,&short,&w,&[128],shape));
    let short=DeviceBuf::from_dev_ptr(w.ptr() as *mut _,b[2]-1);
    refuse!("short_aux",pro_index_ops::scores(&mut scores,&mut dot,&q,&k,&short,&[128],shape));
    let mut short=DeviceBuf::from_dev_ptr(dot.ptr_mut(),b[4]-1);
    refuse!("short_aux",pro_index_ops::scores(&mut scores,&mut short,&q,&k,&w,&[128],shape));
    let mut short=DeviceBuf::from_dev_ptr(seq.ptr_mut(),3);
    refuse!("short_aux",pro_index_ops::select(&mut ids,&scores,&mut short,&mut aux,&mut aux_idx,&[128],128,shape));
    let mut short=DeviceBuf::from_dev_ptr(aux.ptr_mut(),a-1);
    refuse!("short_aux",pro_index_ops::select(&mut ids,&scores,&mut seq,&mut short,&mut aux_idx,&[128],128,shape));
    let mut short=DeviceBuf::from_dev_ptr(aux_idx.ptr_mut(),a-1);
    refuse!("short_aux",pro_index_ops::select(&mut ids,&scores,&mut seq,&mut aux,&mut short,&[128],128,shape));
    let pinned=DeviceBuf::alloc_pinned(b[2])?;
    refuse!("pinned",pro_index_ops::scale_head_weights(&mut scaled,&pinned,1));
    let mut pinned=DeviceBuf::alloc_pinned(b[2])?;
    refuse!("pinned",pro_index_ops::scale_head_weights(&mut pinned,&w,1));
    let pinned=DeviceBuf::alloc_pinned(b[0])?;
    refuse!("pinned",pro_index_ops::scores(&mut scores,&mut dot,&pinned,&k,&w,&[128],shape));
    let pinned=DeviceBuf::alloc_pinned(b[1])?;
    refuse!("pinned",pro_index_ops::scores(&mut scores,&mut dot,&q,&pinned,&w,&[128],shape));
    let pinned=DeviceBuf::alloc_pinned(b[2])?;
    refuse!("pinned",pro_index_ops::scores(&mut scores,&mut dot,&q,&k,&pinned,&[128],shape));
    let mut pinned=DeviceBuf::alloc_pinned(b[3])?;
    refuse!("pinned",pro_index_ops::scores(&mut pinned,&mut dot,&q,&k,&w,&[128],shape));
    let mut pinned=DeviceBuf::alloc_pinned(b[4])?;
    refuse!("pinned",pro_index_ops::scores(&mut scores,&mut pinned,&q,&k,&w,&[128],shape));
    let pinned=DeviceBuf::alloc_pinned(b[3])?;
    refuse!("pinned",pro_index_ops::select(&mut ids,&pinned,&mut seq,&mut aux,&mut aux_idx,&[128],128,shape));
    let mut pinned=DeviceBuf::alloc_pinned(b[5])?;
    refuse!("pinned",pro_index_ops::select(&mut pinned,&scores,&mut seq,&mut aux,&mut aux_idx,&[128],128,shape));
    let mut pinned=DeviceBuf::alloc_pinned(4)?;
    refuse!("pinned",pro_index_ops::select(&mut ids,&scores,&mut pinned,&mut aux,&mut aux_idx,&[128],128,shape));
    let mut pinned=DeviceBuf::alloc_pinned(a)?;
    refuse!("pinned",pro_index_ops::select(&mut ids,&scores,&mut seq,&mut pinned,&mut aux_idx,&[128],128,shape));
    let mut pinned=DeviceBuf::alloc_pinned(a)?;
    refuse!("pinned",pro_index_ops::select(&mut ids,&scores,&mut seq,&mut aux,&mut pinned,&[128],128,shape));
    let neighbor=(device+1)%8;
    ig_kernels::set_device(neighbor)?;
    ig_engine::pro_check_budget(b[0] as u64,ig_kernels::mem_info(neighbor)?.0 as u64,reserve)?;
    let foreign_q=DeviceBuf::alloc(b[0])?;
    let foreign_w=DeviceBuf::alloc(b[2])?;
    let foreign_score=DeviceBuf::alloc(b[3])?;
    let foreign_activation=ProBf16Activation::upload(&vec![0;b[0]],1,8192,neighbor,reserve)?;
    ig_kernels::set_device(device)?;
    refuse!("foreign_device",pro_index_ops::scale_head_weights(&mut scaled,&foreign_w,1));
    refuse!("foreign_device",pro_index_ops::scores(&mut scores,&mut dot,&foreign_q,&k,&w,&[128],shape));
    refuse!("foreign_device",pro_index_ops::select(&mut ids,&foreign_score,&mut seq,&mut aux,&mut aux_idx,&[128],128,shape));
    for bad in [ProIndexGeometry { m:0,..shape },ProIndexGeometry { m:129,..shape },
                ProIndexGeometry { capacity:127,..shape },ProIndexGeometry { capacity:262272,..shape }] {
        refuse!("geometry",pro_index_ops::scores(&mut scores,&mut dot,&q,&k,&w,&[128],bad));
        refuse!("geometry",pro_index_ops::select(&mut ids,&scores,&mut seq,&mut aux,&mut aux_idx,&[128],128,bad));
    }
    for m in [0,129] { refuse!("geometry",pro_index_ops::scale_head_weights(&mut scaled,&w,m)); }
    for live in [vec![],vec![129],vec![1,1]] {
        refuse!("metadata",pro_index_ops::scores(&mut scores,&mut dot,&q,&k,&w,&live,shape));
        refuse!("metadata",pro_index_ops::select(&mut ids,&scores,&mut seq,&mut aux,&mut aux_idx,&live,128,shape));
    }
    refuse!("metadata",pro_index_ops::select(&mut ids,&scores,&mut seq,&mut aux,&mut aux_idx,&[128],i32::MAX as u32,shape));
    for value in [0x7fc0u16,0x7f80,0xff80] {
        let mut raw=vec![0;b[2]]; raw[..2].copy_from_slice(&value.to_le_bytes());
        let bad=upload(&raw)?;
        refuse!("device_values",pro_index_ops::scale_head_weights(&mut scaled,&bad,1));
        for (which,&size) in b.iter().take(3).enumerate() {
            let mut raw=vec![0;size]; raw[..2].copy_from_slice(&value.to_le_bytes());
            let bad=upload(&raw)?;
            let (qq,kk,ww)=match which { 0=>(&bad,&k,&w),1=>(&q,&bad,&w),_=>(&q,&k,&bad) };
            refuse!("device_values",pro_index_ops::scores(&mut scores,&mut dot,qq,kk,ww,&[128],shape));
        }
    }
    for product in [false,true] {
        let mut qb=vec![0;b[0]]; let mut kb=vec![0;b[1]]; let mut wb=vec![0;b[2]];
        qb[..2].copy_from_slice(&(if product {0x3f80u16}else{0x7f7fu16}).to_le_bytes());
        kb[..2].copy_from_slice(&0x7f7fu16.to_le_bytes());
        wb[..2].copy_from_slice(&(if product {0x7f7fu16}else{0x3f80u16}).to_le_bytes());
        let qq=upload(&qb)?; let kk=upload(&kb)?; let ww=upload(&wb)?;
        refuse!("device_values",pro_index_ops::scores(&mut scores,&mut dot,&qq,&kk,&ww,&[128],shape));
    }
    for value in [f32::NAN,f32::INFINITY,f32::NEG_INFINITY] {
        let mut raw=vec![0;b[3]]; raw[..4].copy_from_slice(&value.to_le_bytes());
        let bad=upload(&raw)?;
        refuse!("device_values",pro_index_ops::select(&mut ids,&bad,&mut seq,&mut aux,&mut aux_idx,&[128],128,shape));
    }
    let mut raw:Vec<_>=(0..128).flat_map(|i|(if i==0 {1f32}else{f32::NEG_INFINITY}).to_le_bytes()).collect();
    raw[4..8].copy_from_slice(&0f32.to_le_bytes());
    let bad=upload(&raw)?;
    refuse!("device_values",pro_index_ops::select(&mut ids,&bad,&mut seq,&mut aux,&mut aux_idx,&[1],128,shape));
    for (pos,cached,cap,offset) in [(vec![],0,128,128),(vec![3;129],1,128,128),(vec![1048576],1,128,128),
        (vec![3],129,128,128),(vec![3],1,127,128),(vec![3],1,262272,128),(vec![3],1,128,i32::MAX as u32)] {
        refuse!("metadata",ctx2.metadata(&pos,cached,cap,offset));
    }
    let good_q=ProBf16Activation::upload(&vec![0;b[0]],1,8192,device,reserve)?;
    let good_k=ctx2.keys(ProBf16Activation::upload(&vec![0;b[1]],128,128,device,reserve)?)?;
    let good_w=ctx2.folded_weights(ProBf16Activation::upload(&vec![0;b[2]],1,64,device,reserve)?)?;
    let good_m=ctx2.metadata(&[3],1,128,128)?;
    refuse!("foreign_device",ctx2.score(&foreign_activation,&good_k,&good_w,&good_m));
    let bad_q=ProBf16Activation::upload(&vec![0;8191*2],1,8191,device,reserve)?;
    refuse!("typed_geometry",ctx2.score(&bad_q,&good_k,&good_w,&good_m));
    let bad_q=ProBf16Activation::upload(&vec![0;b[0]*2],2,8192,device,reserve)?;
    refuse!("typed_geometry",ctx2.score(&bad_q,&good_k,&good_w,&good_m));
    let bad_w=ctx2.folded_weights(ProBf16Activation::upload(&vec![0;b[2]*2],2,64,device,reserve)?)?;
    refuse!("typed_geometry",ctx2.score(&good_q,&good_k,&bad_w,&good_m));
    let bad_k=ctx2.keys(ProBf16Activation::upload(&vec![0;b[1]*2],256,128,device,reserve)?)?;
    refuse!("typed_geometry",ctx2.score(&good_q,&bad_k,&good_w,&good_m));
    let bad_m=ctx2.metadata(&[3],1,256,128)?;
    refuse!("typed_geometry",ctx2.score(&good_q,&good_k,&good_w,&bad_m));
    refuse!("typed_role",ctx2.folded_weights(ProBf16Activation::upload(&[0;63*2],1,63,device,reserve)?));
    refuse!("typed_role",ctx2.keys(ProBf16Activation::upload(&vec![0;128*127*2],128,127,device,reserve)?));
    for layer in [0,3] { refuse!("typed_role",ProIndexScorer::load(Arc::clone(&source),rank,layer,device,reserve)); }
    let other=Arc::new(ProCheckpoint::open(&checkpoint)?);
    let other=ProIndexScorer::load(other,rank,2,device,reserve)?;
    let other_w=other.folded_weights(ProBf16Activation::upload(&vec![0;b[2]],1,64,device,reserve)?)?;
    let other_k=other.keys(ProBf16Activation::upload(&vec![0;b[1]],128,128,device,reserve)?)?;
    let other_m=other.metadata(&[3],1,128,128)?;
    refuse!("provenance",ctx2.score(&good_q,&good_k,&other_w,&good_m));
    refuse!("provenance",ctx2.score(&good_q,&other_k,&good_w,&good_m));
    refuse!("provenance",ctx2.score(&good_q,&good_k,&good_w,&other_m));
    let other_w=ctx4.folded_weights(ProBf16Activation::upload(&vec![0;b[2]],1,64,device,reserve)?)?;
    refuse!("provenance",ctx2.score(&good_q,&good_k,&other_w,&good_m));
    let expected=json!({"alias":3,"short_output":3,"short_input":3,"short_aux":6,"pinned":12,"foreign_device":4,
        "geometry":10,"metadata":14,"device_values":18,"typed_geometry":5,"typed_role":4,"provenance":4});
    if serde_json::to_value(&counts)?!=expected || counts.values().sum::<usize>()!=86 {
        return Err("index rejection matrix differs from its frozen counts".into());
    }
    counts
}
