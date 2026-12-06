{
    use std::collections::BTreeMap;
    use ig_kernels::pro_sparse_ops::ProSparseRunner;
    fn upload(x:&[u8])->R<DeviceBuf>{let mut d=DeviceBuf::alloc(x.len())?;d.write(0,x)?;Ok(d)}
    fn invoke(r:&ProSparseRunner,o:&mut DeviceBuf,x:[&DeviceBuf;8],s:ProSparseGeometry)->Result<pro_sparse_ops::ProSparseRun,String>{
        pro_sparse_ops::run(r,o,ProSparseInputs {q:x[0],swa:x[1],dense:x[2],pages:x[3],seq:x[4],cumq:x[5],lengths:x[6],sinks:x[7]},s)
    }
    let mut counts:BTreeMap<&str,usize>=BTreeMap::new();
    macro_rules! refuse {($name:literal,$call:expr)=>{{
        if ($call).is_ok(){return Err(concat!("attention negative accepted: ",$name).into());}
        *counts.entry($name).or_default()+=1;
    }};}
    let ctx=contexts.get(&2).ok_or("negative context absent")?;
    let shape=ProSparseGeometry {m:1,width:256,swa_rows:1,dense_rows:1};let b=shape.bytes()?;
    let mut pages=vec![-1i32;256];pages[0]=0;pages[128]=0;
    let encode=|v:&[i32]|v.iter().flat_map(|n|n.to_le_bytes()).collect::<Vec<_>>();
    let host=[vec![0;b[0]],vec![0;b[1]],vec![0;b[2]],encode(&pages),encode(&[1]),encode(&[0,1]),encode(&[129]),vec![0;b[7]]];
    let inputs:Vec<_>=host.iter().map(|x|upload(x)).collect::<R<_>>()?;
    let baseline=||std::array::from_fn(|i|&inputs[i]);
    let mut output=DeviceBuf::alloc(b[0])?;
    for i in 0..8 {
        let short=DeviceBuf::from_dev_ptr(inputs[i].ptr() as *mut _,b[i]-1);
        let mut x=baseline();x[i]=&short;
        refuse!("short_input",invoke(ctx.runner(),&mut output,x,shape));
        let pinned=DeviceBuf::alloc_pinned(b[i])?;let mut x=baseline();x[i]=&pinned;
        refuse!("pinned",invoke(ctx.runner(),&mut output,x,shape));
        let mut alias=DeviceBuf::from_dev_ptr(inputs[i].ptr() as *mut _,b[0]);
        refuse!("alias",invoke(ctx.runner(),&mut alias,baseline(),shape));
    }
    let mut short=DeviceBuf::from_dev_ptr(output.ptr_mut(),b[0]-1);
    refuse!("short_output",invoke(ctx.runner(),&mut short,baseline(),shape));
    let mut pinned=DeviceBuf::alloc_pinned(b[0])?;
    refuse!("pinned",invoke(ctx.runner(),&mut pinned,baseline(),shape));
    let neighbor=(device+1)%8;ig_kernels::set_device(neighbor)?;
    let foreign:Vec<_>=b.iter().map(|&n|DeviceBuf::alloc(n).map_err(Into::into)).collect::<R<_>>()?;
    let mut foreign_output=DeviceBuf::alloc(b[0])?;
    let foreign_runner=ProSparseRunner::new(reserve)?;
    ig_kernels::set_device(device)?;
    for i in 0..8 {let mut x=baseline();x[i]=&foreign[i];refuse!("foreign_device",invoke(ctx.runner(),&mut output,x,shape));}
    refuse!("foreign_device",invoke(ctx.runner(),&mut foreign_output,baseline(),shape));
    refuse!("runner_device",invoke(&foreign_runner,&mut output,baseline(),shape));
    for bad in [ProSparseGeometry {m:0,..shape},ProSparseGeometry {m:129,..shape},
        ProSparseGeometry {width:127,..shape},ProSparseGeometry {width:257,..shape},
        ProSparseGeometry {swa_rows:0,..shape},ProSparseGeometry {swa_rows:16385,..shape},
        ProSparseGeometry {dense_rows:262145,..shape}] {
        refuse!("geometry",invoke(ctx.runner(),&mut output,baseline(),bad));
    }
    let metadata_faults:[(usize,usize,i32);12]=[(3,0,-2),(3,0,1),(3,128,-1),(3,128,1),(3,255,0),
        (6,0,127),(6,0,257),(4,0,0),(4,0,1048577),(5,0,1),(5,1,2),(3,0,-1)];
    for (which,index,value) in metadata_faults {
        let mut bad=host[which].clone();bad[index*4..index*4+4].copy_from_slice(&value.to_le_bytes());
        let altered=upload(&bad)?;let mut x=baseline();x[which]=&altered;
        refuse!("device_metadata",invoke(ctx.runner(),&mut output,x,shape));
        let mut h=host.clone();h[which]=bad;
        refuse!("host_metadata",ctx.tables(shape,&i32s(&h[3])?,&i32s(&h[4])?,&i32s(&h[5])?,&i32s(&h[6])?));
    }
    for (which,index,value) in [(4usize,0usize,128i32),(4,0,2),(3,1,0),(3,127,0)] {
        let mut bad=host[which].clone();bad[index*4..index*4+4].copy_from_slice(&value.to_le_bytes());
        let altered=upload(&bad)?;let mut x=baseline();x[which]=&altered;
        refuse!("causal_metadata",invoke(ctx.runner(),&mut output,x,shape));
        let mut h=host.clone();h[which]=bad;
        refuse!("causal_metadata",ctx.tables(shape,&i32s(&h[3])?,&i32s(&h[4])?,&i32s(&h[5])?,&i32s(&h[6])?));
    }
    for i in 0..3 {for value in [0x7fc0u16,0x7f80,0xff80] {
        let mut raw=host[i].clone();raw[..2].copy_from_slice(&value.to_le_bytes());
        let altered=upload(&raw)?;let mut x=baseline();x[i]=&altered;
        refuse!("device_values",invoke(ctx.runner(),&mut output,x,shape));
    }}
    for value in [f32::NAN,f32::INFINITY,f32::NEG_INFINITY] {
        let mut raw=host[7].clone();raw[..4].copy_from_slice(&value.to_le_bytes());
        let altered=upload(&raw)?;let mut x=baseline();x[7]=&altered;
        refuse!("device_values",invoke(ctx.runner(),&mut output,x,shape));
        refuse!("typed_sink",ctx.fixture_sink(&raw));
    }
    for i in [1,2] {
        let mut raw=host[i].clone();raw[1024..1026].copy_from_slice(&0x3f80u16.to_le_bytes());
        let altered=upload(&raw)?;let mut x=baseline();x[i]=&altered;
        refuse!("device_values",invoke(ctx.runner(),&mut output,x,shape));
    }
    for product in [false,true] {
        let mut qr=host[0].clone();let mut kr=host[1].clone();
        qr[..2].copy_from_slice(&(if product{0x7f7fu16}else{0u16}).to_le_bytes());
        kr[..2].copy_from_slice(&0x7f7fu16.to_le_bytes());
        let q=upload(&qr)?;let k=upload(&kr)?;let mut x=baseline();x[0]=&q;x[1]=&k;
        refuse!("device_values",invoke(ctx.runner(),&mut output,x,shape));
    }
    refuse!("typed_sink",ctx.fixture_sink(&[0;256]));
    let q=ProBf16Activation::upload(&host[0],1,65536,device,reserve)?;
    let kv=ProBf16Activation::upload(&[0;1024],1,512,device,reserve)?;
    let swa=ctx.pool(&kv,ProSparsePoolRole::Swa)?;let dense=ctx.pool(&kv,ProSparsePoolRole::Dense)?;
    let table=ctx.tables(shape,&pages,&[1],&[0,1],&[129])?;
    let narrow=ProBf16Activation::upload(&vec![0;65535*2],1,65535,device,reserve)?;
    refuse!("typed_geometry",ctx.apply(&narrow,&swa,&dense,&table));
    let rows=ProBf16Activation::upload(&vec![0;b[0]*2],2,65536,device,reserve)?;
    refuse!("typed_geometry",ctx.apply(&rows,&swa,&dense,&table));
    let narrow=ProBf16Activation::upload(&[0;1022],1,511,device,reserve)?;
    refuse!("typed_geometry",ctx.pool(&narrow,ProSparsePoolRole::Swa));
    refuse!("typed_role",ctx.apply(&q,&dense,&swa,&table));
    let empty=ctx.empty_dense_pool()?;
    refuse!("typed_geometry",ctx.apply(&q,&swa,&empty,&table));
    for other in [ProSparseAttention::load(Arc::new(ProCheckpoint::open(&checkpoint)?),rank,2,device,reserve)?,
        ProSparseAttention::load(Arc::clone(&source),rank,4,device,reserve)?] {
        let s=other.pool(&kv,ProSparsePoolRole::Swa)?;let d=other.pool(&kv,ProSparsePoolRole::Dense)?;
        let t=other.tables(shape,&pages,&[1],&[0,1],&[129])?;
        refuse!("provenance",ctx.apply(&q,&s,&dense,&table));
        refuse!("provenance",ctx.apply(&q,&swa,&d,&table));
        refuse!("provenance",ctx.apply(&q,&swa,&dense,&t));
        refuse!("provenance",ctx.apply_with_sink(&q,&swa,&dense,&table,other.native_sink()));
    }
    refuse!("typed_layer",ProSparseAttention::load(Arc::clone(&source),rank,61,device,reserve));
    let fields=[9512960,4096,75776,9437184,144,148,64,512,0,2,0,9,2,8,1,9];
    for (slot,value) in [(0,9512961),(1,4095),(2,75775),(3,9437183),(4,145),(5,147),
        (6,128),(7,129),(8,2),(9,1),(10,2),(11,0),(12,u64::MAX),(13,0)] {
        let mut bad=fields;bad[slot]=value;
        refuse!("workspace_plan",pro_sparse_ops::ProSparseWorkspace::from_fields(bad,8));
    }
    let excessive=ProSparseRunner::new(u64::MAX)?;
    refuse!("workspace_budget",invoke(&excessive,&mut output,baseline(),shape));
    let expected=json!({"short_input":8,"short_output":1,"pinned":9,"alias":8,"foreign_device":9,"runner_device":1,
        "geometry":7,"device_metadata":12,"host_metadata":12,"device_values":16,"typed_sink":4,
        "typed_geometry":4,"typed_role":1,"provenance":8,"typed_layer":1,"workspace_plan":14,"workspace_budget":1,"causal_metadata":8});
    if serde_json::to_value(&counts)?!=expected || counts.values().sum::<usize>()!=124 {
        return Err("attention rejection counts differ from the frozen matrix".into());
    }
    counts
}
