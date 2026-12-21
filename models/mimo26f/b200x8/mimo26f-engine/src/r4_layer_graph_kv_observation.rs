//! Read-only complete visible KV witness, retaining untouched original owned blocks.
use super::*;
use mimo26f_kernels::kv_dev::{KvGeometry,KvTables};
use std::path::Path;
#[derive(Clone,Debug,PartialEq,Eq)]
struct Row {kind:&'static str,slot:u32,position:u32,physical:u32,source_offset:usize,packed_offset:usize,bytes:usize}
fn refuse(message:&str)->Error{Error::new(format!("layer-major visible KV observation: {message}"))}
fn rows(g:&KvGeometry,request:u32,last:u32,table:&[u32],owned:&[u32])->Result<Vec<Row>> {
    g.validate().map_err(kernel)?;
    if (g.table_stride,g.block_tokens,g.layers,g.full_layers,g.pass_bytes,g.scale_bytes,g.rot_bytes,g.row_bytes)!=(8,128,78,21,1024,0,128,260)
        || request>=8 || g.blocks!=request+1 || owned!=[request]
        || g.block_bytes!=12200448 || g.mla_region_bytes!=11501568 || request>=8 || last>=128 || table.len()!=64 || owned.len()!=1 {
        return Err(refuse("original fixed-owner BF16 geometry and one owned block required"));
    }
    let mut rows=Vec::new();let mut offset=0;
    for position in 0..=last {
        let start=request as usize*g.table_stride as usize;
        let physical=KvTables::resolve_row(&table[start..start+g.table_stride as usize],g.blocks,g.block_tokens,position).map_err(kernel)?;
        if !owned.contains(&physical){return Err(refuse("visible row resolves outside the actual retained owner placement"));}
        for (kind,count,bytes)in [("mla",g.layers,g.per_token_mla as usize),("indexer",g.full_layers,g.row_bytes as usize)] {
            for slot in 0..count {
                let absolute=if kind=="mla"{g.mla_offset(physical,slot,position)}else{g.indexer_offset(physical,slot,position)}.map_err(kernel)?;
                let relative=absolute-physical as u64*g.block_bytes;
                if relative.checked_add(bytes as u64).is_none_or(|end|end>g.block_bytes){return Err(refuse("actual initialized row escapes original physical block"));}
                rows.push(Row{kind,slot,position,physical,source_offset:relative as usize,packed_offset:offset,bytes});offset+=bytes;
            }
        }
    }
    Ok(rows)
}
fn gather(rows:&[Row],blocks:&std::collections::BTreeMap<u32,Vec<u8>>)->Result<Vec<u8>> {
    let mut packed=Vec::new();
    for row in rows {
        if packed.len()!=row.packed_offset{return Err(refuse("visible packed row order changed"));}
        let source=blocks.get(&row.physical).ok_or_else(||refuse("actual owned block image absent"))?;
        let end=row.source_offset.checked_add(row.bytes).ok_or_else(||refuse("visible row end overflow"))?;
        if end>source.len(){return Err(refuse("visible row exceeds complete raw owned block"));}
        packed.extend_from_slice(&source[row.source_offset..end]);
    }
    Ok(packed)
}
fn save(directory:&Path,name:&str,bytes:&[u8])->Result<()> {
    use std::io::Write;
    let mut file=std::fs::OpenOptions::new().create_new(true).write(true).open(directory.join(name)).map_err(|e|refuse(&e.to_string()))?;
    file.write_all(bytes).map_err(|e|refuse(&e.to_string()))
}
fn request_boundary(prefix:u32,tokens:u32,forward:u64,position:u32)->Result<()> {
    let expected=match prefix {3=>16,32|64=>32,_=>return Err(refuse("original observed prefix shape required"))};
    if tokens!=expected || forward==0 || forward%u64::from(tokens)!=0 || position!=prefix+tokens-2 {
        return Err(refuse("actual original request tokens, completed forward or last position changed"));
    }
    Ok(())
}
impl EagerForwardDevice {
    /// # Safety
    /// The original owned eager exit must have actually drained this compute
    /// stream with all model owners alive. Formal timing never enables this path.
    pub unsafe fn r4_graph_visible_kv_observation_after_actual_drain(&self,tokens:u32)->Result<Option<serde_json::Value>> {
        let Some(directory)=std::env::var_os("IG_MIMO26F_R4_LAYER_GRAPH_KV_OUTPUT")else{return Ok(None);};
        if std::env::var("IG_MIMO26F_R4_DECODE_LAYER_OBSERVATION").as_deref()!=Ok("1")
            || self.cfg.layers!=78 || self.cfg.mtp_head || self.r2_poisoned.get() {return Err(refuse("complete observed fixed-owner request required"));}
        let directory=std::path::PathBuf::from(directory);
        if !directory.is_absolute() || directory.components().any(|c|matches!(c,std::path::Component::ParentDir)){return Err(refuse("absolute observation output directory required"));}
        std::fs::create_dir_all(&directory).map_err(|e|refuse(&e.to_string()))?;
        if !std::fs::symlink_metadata(&directory).map_err(|e|refuse(&e.to_string()))?.file_type().is_dir(){return Err(refuse("actual observation directory is not a real directory"));}
        let arena=self.kv.as_ref().ok_or_else(||refuse("original KV owner absent"))?;
        let KvBacking::Ranked(rank)=&arena.dev else{return Err(refuse("original ranked KV placement required"));};
        let prefix=crate::r4_prefill_state::mode_rows()?;
        request_boundary(prefix,tokens,self.forward_id,arena.position)?;
        if arena.dtype!=KvDtype::Bf16 {return Err(refuse("original visible request dtype changed"));}
        let g=*arena.dev.geometry();
        crate::r4_layer_graph::check_rank_kv_geometry(&g,self.my_rank,arena.request,rank.blocks(),&arena.full_layers)?;
        let owned=self.owned_device_kv()?;
        let (blocks,table)=unsafe{owned.layer_graph_backing(arena.request)}.map_err(|e|refuse(&e.to_string()))?;
        let shared=std::sync::Arc::clone(self.r4_return_compute_stream.as_ref().ok_or_else(||refuse("original retained compute stream absent"))?);
        let _stream=shared.lock().map_err(|_|refuse("actual observation stream owner poisoned"))?;
        let completion=self.r4_attention_rope_frame.as_ref().ok_or_else(||refuse("actual fixed head drain owner absent"))?.fixed_head_metrics();
        if completion["completed_forward"].as_u64()!=Some(self.forward_id) || completion["last_position"].as_u64()!=Some(u64::from(arena.position))
            || completion["poisoned"].as_bool()!=Some(false) {return Err(refuse("original actual pass drain acknowledgement absent or failed"));}
        let mut table_raw=vec![0;g.table_bytes()as usize];
        if let Err(e)=table.read(0,&mut table_raw){eprintln!("layer-major visible KV table read unknown: {e}; abort with owners alive");std::process::abort();}
        let table_values:Vec<u32>=table_raw.chunks_exact(4).map(|v|u32::from_le_bytes(v.try_into().unwrap())).collect();
        let rows=rows(&g,arena.request,arena.position,&table_values,rank.blocks())?;
        let stem=format!("owner-{}-forward-{}",self.my_rank,self.forward_id);let table_file=format!("{stem}-table.u32");save(&directory,&table_file,&table_raw)?;
        let mut originals=std::collections::BTreeMap::new();let mut raw_files=Vec::new();
        for &physical in rank.blocks() {
            let mut raw=vec![0;g.block_bytes as usize];let offset=(physical as u64*g.block_bytes)as usize;
            if let Err(e)=blocks.read(offset,&mut raw){eprintln!("layer-major visible KV owned block read unknown: {e}; abort with owners alive");std::process::abort();}
            let name=format!("{stem}-physical-{physical}.bin");save(&directory,&name,&raw)?;
            raw_files.push(serde_json::json!({"physical":physical,"file":name,"bytes":raw.len()}));originals.insert(physical,raw);
        }
        let packed=gather(&rows,&originals)?;let packed_file=format!("{stem}-visible.bin");save(&directory,&packed_file,&packed)?;
        let index_file=format!("{stem}-layout.json");
        let geometry=serde_json::json!({"blocks":g.blocks,"table_stride":g.table_stride,"block_tokens":g.block_tokens,"block_bytes":g.block_bytes,"mla_region_bytes":g.mla_region_bytes,"per_token_mla":g.per_token_mla,"pass_bytes":g.pass_bytes,"scale_bytes":g.scale_bytes,"rot_bytes":g.rot_bytes,"layers":g.layers,"full_layers":g.full_layers,"row_bytes":g.row_bytes});
        let meta=serde_json::json!({"schema":1,"owner":self.my_rank,"request":arena.request,"forward":self.forward_id,"position":arena.position,"visible_positions":arena.position+1,"full_layer_ids":arena.full_layers,"original_pass_completed_forward":completion["completed_forward"],"geometry":geometry,"table_file":table_file,"table_bytes":table_raw.len(),"owned_blocks":raw_files,"packed_file":packed_file,"packed_bytes":packed.len(),"index_file":index_file,"rows":rows.len(),"explicit_new_device_bytes":0,"explicit_new_pinned_bytes":0,"explicit_new_events":0,"timing_eligible":false,"scope":"Every initialized visible MLA and indexer byte; complete original owned block retained, uninitialized bytes are not a deterministic reference"});
        let mut index=meta.clone();index["entries"]=serde_json::json!(rows.iter().map(|row|serde_json::json!({"kind":row.kind,"slot":row.slot,"position":row.position,"physical":row.physical,"source_offset":row.source_offset,"packed_offset":row.packed_offset,"bytes":row.bytes})).collect::<Vec<_>>());let bytes=serde_json::to_vec(&index).map_err(|e|refuse(&e.to_string()))?;save(&directory,&index_file,&bytes)?;
        Ok(Some(meta))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn full_layers()->Vec<u16>{let mut full=vec![0,1,2];full.extend((6..78u16).step_by(4));full}
    fn geometry(owner:u8)->KvGeometry {
        let cfg=crate::kv::KvConfig{layers:78,full_layers:full_layers(),block_tokens:128,max_tokens:128,dtype:KvDtype::Bf16};
        crate::rank_arena::RankGeometry::derive(owner,8,1,1,8).unwrap().device_geometry(&cfg).unwrap()
    }
    #[test]fn actual_cli_request_boundary_covers_short_and_wide_complete_requests(){
        for (prefix,tokens,last) in [(3,16,17),(32,32,62),(64,32,94)] {
            for epoch in 1..=3u64 {
                let forward=u64::from(tokens)*epoch;
                request_boundary(prefix,tokens,forward,last).unwrap();
                for bad in [0,1,tokens-1,tokens+1] {assert!(request_boundary(prefix,bad,forward,last).is_err());}
                for bad in [0,forward-1,forward+1] {assert!(request_boundary(prefix,tokens,bad,last).is_err());}
                for bad in [last-1,last+1,127,128] {assert!(request_boundary(prefix,tokens,forward,bad).is_err());}
            }
        }
        assert!(request_boundary(32,16,16,46).is_err());
        assert!(request_boundary(64,16,16,78).is_err());
        for prefix in [0,1,31,63,65,u32::MAX] {assert!(request_boundary(prefix,32,32,94).is_err());}
    }
    #[test]fn actual_minimal_rank_geometry_from_original_allocator_binds_native_contract(){
        let mut fixture=String::new();
        for owner in 0..8u8 {
            let g=geometry(owner);let request=u32::from(owner);let full=full_layers();
            assert_eq!(g.blocks,request+1);assert_eq!(g.table_stride,8);assert_eq!(g.table_bytes(),256);
            crate::r4_layer_graph::check_rank_kv_geometry(&g,owner,request,&[request],&full).unwrap();
            let mut bad=g;bad.blocks=if owner==7{7}else{8};assert!(crate::r4_layer_graph::check_rank_kv_geometry(&bad,owner,request,&[request],&full).is_err());
            assert!(crate::r4_layer_graph::check_rank_kv_geometry(&g,owner,request,&[(request+1)%8],&full).is_err());
            bad=g;bad.table_stride=7;assert!(crate::r4_layer_graph::check_rank_kv_geometry(&bad,owner,request,&[request],&full).is_err());
            fixture.push_str(&format!("{owner} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}\n",g.blocks,g.table_stride,g.block_tokens,g.block_bytes,g.mla_region_bytes,g.per_token_mla,g.pass_bytes,g.scale_bytes,g.rot_bytes,g.layers,g.full_layers,g.row_bytes,g.blocks as u64*g.block_bytes,g.table_bytes(),16));
        }
        // CPU-only cross-language fixture: original numeric geometry, no GPU pointer.
        if let Some(path)=std::env::var_os("IG_MIMO26F_R4_KV_GEOMETRY_CPU_OUTPUT") {
            use std::io::Write;let mut file=std::fs::OpenOptions::new().create_new(true).write(true).open(path).unwrap();file.write_all(fixture.as_bytes()).unwrap();
        }
    }
    #[test]fn every_visible_row_uses_original_position_major_geometry_and_owned_table(){
        for owner in 0..8u32 {let g=geometry(owner as u8);let mut table=vec![u32::MAX;64];table[owner as usize*8]=owner;
            for last in [0,17,45,62,78,94,127] {let records=rows(&g,owner,last,&table,&[owner]).unwrap();assert_eq!(records.len(),(last as usize+1)*99);
                for (i,row)in records.iter().enumerate(){let position=(i/99)as u32;let within=i%99;let (kind,slot,source,bytes)=if within<78{("mla",within as u32,(position as usize*78+within)*1152,1152)}else{("indexer",(within-78)as u32,11501568+(position as usize*21+within-78)*260,260)};assert_eq!((row.kind,row.slot,row.position,row.physical,row.source_offset,row.bytes),(kind,slot,position,owner,source,bytes));}
                assert_eq!(records.last().unwrap().packed_offset+records.last().unwrap().bytes,(last as usize+1)*95316);
            }
        }
    }
    #[test]fn foreign_unplaced_capacity_and_wrong_geometry_refuse_before_read(){
        let g=geometry(7);let mut table=vec![u32::MAX;64];table[7*8]=7;
        for (request,last,owned)in [(0,17,vec![7]),(7,128,vec![7]),(7,17,vec![0]),(7,17,vec![]),(8,17,vec![7])] {assert!(rows(&g,request,last,&table,&owned).is_err());}
        let mut bad=g;bad.mla_region_bytes-=1;assert!(rows(&bad,7,17,&table,&[7]).is_err());assert!(rows(&g,7,17,&table[..63],&[7]).is_err());
    }
    #[test]fn packed_bytes_are_literal_slices_of_complete_original_owned_block(){
        let g=geometry(0);let mut table=vec![u32::MAX;64];table[0]=0;let records=rows(&g,0,17,&table,&[0]).unwrap();let source:Vec<u8>=(0..g.block_bytes as usize).map(|i|((i*17+i/251)%253)as u8).collect();let mut blocks=std::collections::BTreeMap::new();blocks.insert(0,source.clone());let actual=gather(&records,&blocks).unwrap();let mut expected=Vec::new();
        for p in 0..18usize {expected.extend_from_slice(&source[p*78*1152..(p+1)*78*1152]);expected.extend_from_slice(&source[11501568+p*21*260..11501568+(p+1)*21*260]);}
        assert_eq!(actual,expected);assert_eq!(actual.len(),1715688);let mut bad=records.clone();bad[1].packed_offset+=1;assert!(gather(&bad,&blocks).is_err());blocks.get_mut(&0).unwrap().truncate(100);assert!(gather(&records,&blocks).is_err());
    }
}
