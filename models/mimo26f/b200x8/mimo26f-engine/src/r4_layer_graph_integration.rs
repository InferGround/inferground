//! Actual engine integration of the fixed-input previous-tail/current-attention graph.
use super::*;
use crate::r4_layer_graph::{self as native,Backend,CreateDescriptor,KvView,LayerDescriptor,Matrix,Parents,Span};
use crate::r4_layer_graph_frame::Field;
impl EagerForwardDevice {
    pub(super) fn prepare_r4_layer_graph(&mut self,stream:&Stream)->Result<()> {
        if self.r4_layer_graph.is_some(){return Ok(());}
        let config=self.r4_layer_graph_config.as_ref().ok_or_else(||Error::new("layer graph cold configuration absent"))?.clone();
        if !self.r4_dense_ready || self.body_obs || self.handoff_witness.is_some() || !self.r4_device_history_enabled()
            || self.r2_poisoned.get() || self.r2_weight_views.borrow().is_none() || self.cfg.layers!=78 || self.cfg.mtp_head {
            return Err(Error::new("layer graph requires the complete original prepared fixed-owner path"));
        }
        if self.per_layer_observation() && std::env::var_os("IG_MIMO26F_R4_LAYER_GRAPH_FRAME_OUTPUT").is_none() {
            return Err(Error::new("observed layer graph requires complete physical Frame image output"));
        }
        let (descriptor,parents,compute)={
            let frame=self.r4_layer_graph_values.as_ref().ok_or_else(||Error::new("layer graph original values Frame absent"))?;
            let scratch=frame.native_backing(stream)?;
            let rope=unsafe{self.r4_attention_rope_frame.as_ref().ok_or_else(||Error::new("layer graph original RoPE parent absent"))?.layer_graph_backing(stream)}?;
            if rope.hidden.ptr()!=self.hidden_view()?.ptr(){return Err(Error::new("layer graph hidden is not the original fixed head allocation"));}
            let arena=self.kv.as_ref().ok_or_else(||Error::new("layer graph actual KV absent"))?;
            let params=std::sync::Arc::clone(arena.params_owner.as_ref().ok_or_else(||Error::new("layer graph actual parameter allocation parent absent"))?);
            let g=*arena.dev.geometry();
            let KvBacking::Ranked(rank)=&arena.dev else{return Err(Error::new("layer graph requires the actual ranked KV placement"));};
            native::check_rank_kv_geometry(&g,self.my_rank,arena.request,rank.blocks(),&arena.full_layers)?;
            let owned=self.owned_device_kv()?;
            let (blocks,table)=unsafe{owned.layer_graph_backing(arena.request)}.map_err(|e|Error::new(e.to_string()))?;
            let kv=KvView{blocks:native::span(blocks),table:native::span(table),params:native::span(&arena.params),block_bytes:g.block_bytes,mla_region_bytes:g.mla_region_bytes,blocks_count:g.blocks,table_stride:g.table_stride,block_tokens:g.block_tokens,request:arena.request,layers:g.layers,full_layers:g.full_layers,pass_bytes:g.pass_bytes,scale_bytes:g.scale_bytes,rot_bytes:g.rot_bytes,row_bytes:g.row_bytes};
            let valid=Span{pointer:arena.params.ptr_at(crate::r4_decode_param_view::OFFSET).cast_mut(),bytes:4};
            let descriptor=CreateDescriptor{abi:1,owner:i32::from(self.my_rank),observed:u32::from(self.per_layer_observation()),prefix_rows:crate::r4_prefill_state::mode_rows()?,stream:stream.as_raw(),borrowed_reader_event:frame.borrowed_event(stream)?,scratch:native::span(&scratch),hidden:native::span(&rope.hidden),cos_heads:native::span(&rope.cos),sin_heads:native::span(&rope.sin),indices:native::span(&rope.indices),valid,kv,original_dense_image:std::ptr::null(),rms_epsilon:self.cfg.eps,reserved:0};
            let parents=Parents{scratch,rope,params,retained:Vec::new()};
            let compute=std::sync::Arc::clone(self.r4_return_compute_stream.as_ref().ok_or_else(||Error::new("layer graph actual compute stream absent"))?);
            (descriptor,parents,compute)
        };
        // Install the actual owner before any source warmup, including all error paths.
        self.r4_layer_graph=Some(unsafe{Backend::new(&config,descriptor,parents,compute)}?);
        for layer in 4..78u16 {
            let mut retained=self.r2_history.borrow().as_ref().ok_or_else(||Error::new("layer graph actual history pool absent"))?
                .layer_graph_backing(self.r2_history_identity(),layer)?;
            let history_keys=native::span(&retained[0]);let history_values=native::span(&retained[1]);
            let mut keep=|buffer:DeviceBuf|{let span=native::span(&buffer);retained.push(buffer);span};
            let input_norm=keep(self.norm_weight_f32(layer,"input_layernorm.weight",6144)?);
            let qa_norm=keep(self.norm_weight_f32(layer,"self_attn.q_a_layernorm.weight",2048)?);
            let kv_norm=keep(self.norm_weight_f32(layer,"self_attn.kv_a_layernorm.weight",512)?);
            let post_norm=keep(self.norm_weight_f32(layer,"post_attention_layernorm.weight",6144)?);
            let full_index=self.full_layer_index(layer)?.map_or(-1,|v|v as i32);
            let empty=Span{pointer:std::ptr::null_mut(),bytes:0};
            let (index_wk,index_norm,index_bias)=if full_index>=0 {
                (keep(self.resident_fp8_f32(layer,"self_attn.indexer.wk.weight",128,6144)?),keep(self.resident_bf16_f32(layer,"self_attn.indexer.k_norm.weight",128)?),keep(self.resident_bf16_f32(layer,"self_attn.indexer.k_norm.bias",128)?))
            }else{(empty,empty,empty)};
            let mut matrix=|at:u16,suffix:&str|->Result<Matrix>{
                let weight=keep(self.resident_view(at,suffix)?);
                let scale=keep(self.resident_view(at,&format!("{suffix}{}",crate::weights::SCALE_SUFFIX))?);
                Ok(Matrix{weight,scale})
            };
            let matrices=[matrix(layer-1,"mlp.shared_experts.gate_proj.weight")?,matrix(layer-1,"mlp.shared_experts.up_proj.weight")?,matrix(layer-1,"mlp.shared_experts.down_proj.weight")?,matrix(layer,"self_attn.q_a_proj.weight")?,matrix(layer,"self_attn.kv_a_proj_with_mqa.weight")?,matrix(layer,"self_attn.q_b_proj.weight")?,matrix(layer,"self_attn.kv_b_proj.weight")?,matrix(layer,"self_attn.o_proj.weight")?];
            let descriptor=LayerDescriptor{layer:u32::from(layer),full_index,history_keys,history_values,input_norm,qa_norm,kv_norm,post_norm,index_wk,index_norm,index_bias,matrices};
            self.r4_layer_graph.as_mut().expect("installed partial actual graph owner").add(stream,&descriptor,retained)?;
        }
        self.r4_layer_graph.as_mut().expect("installed actual graph owner").seal(stream)
    }
    pub(super) fn r4_graph_deferred_tail(&self,layer:u16)->bool {self.r4_layer_graph_config.is_some()&&(3..77).contains(&layer)}
    pub(super) fn r4_graph_copy_routed(&self,stream:&Stream,routed:&DeviceBuf)->Result<()> {
        let target=self.r4_layer_graph_values.as_ref().ok_or_else(||Error::new("layer graph original Frame absent"))?.view(stream,Field::Routed)?;
        if routed.bytes()!=24576 || !routed.owns_device_storage(){return Err(Error::new("layer graph routed copy requires the actual original return owner"));}
        unsafe{mimo26f_kernels::d2d_async(stream,target.ptr().cast_mut(),routed.ptr(),24576)}.map_err(host_error)
    }
    pub(super) fn r4_graph_retire_return(&mut self,stream:&Stream,layer:u16,y:crate::r3_workspace::Buffer<'_>)->Result<()> {
        let retirement=if layer>=3&&y.owns_device_storage()&&self.dp8_moe.as_ref().is_some_and(|peer|peer.uses_device_route()) {
            self.r4_route_producer.as_ref().and_then(crate::r4_route_producer::Producer::start_host_observation)
        }else{None};
        unsafe{y.record_return_frame_last_reader(stream)}.map_err(host_error)?;
        let snapshot=y.return_frame_metrics();drop(y);
        if let Some(snapshot)=snapshot {
            if self.r4_return_compute_stream.is_none() || !crate::r4_grouped_moe::return_frames::cold_total_within_reserve(snapshot.measured_device_bytes,self.r4_return_compute_stream_device_bytes) {
                return Err(Error::new("actual fixed output and retained compute stream exceed their deducted reserve"));
            }
            self.r4_route_producer.as_mut().ok_or_else(||Error::new("fixed output retired without its physical source owner"))?.observe_return_frame_after_drop(snapshot)?;
        }
        if let Some(producer)=self.r4_route_producer.as_mut(){producer.observe_output_retirement(retirement);}
        Ok(())
    }
    pub(super) fn compute_r4_graph_layer(&mut self,layer:u16,stream:&Stream,src:Option<&dyn HostBytes>)->Result<()> {
        self.owned_attention_stage()?;self.layer_epoch+=1;
        let arena=self.kv.as_ref().ok_or_else(||Error::new("layer graph current KV absent"))?;
        let position=arena.position;let key_len=position+1;let request=arena.request;let max_tokens=arena.max_tokens;
        let carry_role=trunk_index_carry_role(&arena.full_layers,layer)?;
        self.owned_device_kv()?.admit_layer_graph_reader(request).map_err(|e|Error::new(e.to_string()))?;
        let (_views,missing)=self.r2_history_begin(crate::r2_history::Slot::Mla(layer),position,key_len)?;
        if missing!=[position-1] {return Err(Error::new("layer graph requires the original sole previous BF16 history miss"));}
        let graph=self.r4_layer_graph.as_ref().ok_or_else(||Error::new("layer graph not cold-prepared"))?;
        if graph.observed()!=self.per_layer_observation() || !graph.hidden_matches(&self.hidden_view()?) || self.body_obs || self.handoff_witness.is_some() {
            return Err(Error::new("layer graph captured physical hidden or observation scope changed"));
        }
        let frame=self.r4_attention_rope_frame.as_ref().ok_or_else(||Error::new("layer graph actual RoPE owner absent"))?;
        {
            let arena=self.kv.as_mut().ok_or_else(||Error::new("layer graph actual write arena absent"))?;
            let params=&arena.params;
            let submit=|device:&mut KvDevice|->Result<()> {
                let (blocks,table)=unsafe{device.layer_graph_backing()}.map_err(kernel)?;
                graph.check_kv_parents(blocks,table,params)?;
                unsafe{frame.with_rope(stream,i32::from(self.my_rank),self.forward_id,position,layer,|cos,sin|{
                    crate::r4_decode_param_view::with_valid(params,i32::from(self.my_rank),position,key_len,key_len,|valid|graph.launch(stream,layer,cos,sin,valid))
                })}
            };
            let KvBacking::Ranked(rank)=&mut arena.dev else{return Err(Error::new("layer graph requires the original ranked KV write gate"));};
            rank.submit_trunk_graph_write(request,&self.ownership,position,matches!(carry_role,IndexCarryRole::Publish),submit).map_err(|e|Error::new(e.to_string()))?;
        }
        self.r4_decode_param_view_calls=self.r4_decode_param_view_calls.checked_add(1).ok_or_else(||Error::new("layer graph metadata view counter overflow"))?;
        match carry_role {
            IndexCarryRole::Publish=>{
                let indices=unsafe{frame.static_index_view(stream,i32::from(self.my_rank),self.forward_id,position,layer,key_len,self.r4_short_indexer_enabled,self.all_selected_order==indexer::AllSelectedOrder::Ascending,self.r4_decode_param_view&&max_tokens==128)}?;
                self.index_carry=Some((layer,indices));self.index_carry_stamp=Some(TopkStamp{forward_id:self.forward_id,owner_rank:self.my_rank});
                self.r4_short_indexer_calls=self.r4_short_indexer_calls.checked_add(1).ok_or_else(||Error::new("layer graph short indexer counter overflow"))?;
            }
            IndexCarryRole::Reuse{from}=>{
                let stamp=self.index_carry_stamp.ok_or_else(||Error::new("layer graph reused index lacks actual provenance"))?;
                check_stamp(stamp,TopkStamp{forward_id:self.forward_id,owner_rank:self.my_rank},0).map_err(|e|Error::new(e.to_string()))?;
                if !self.index_carry.as_ref().is_some_and(|(layer,indices)|*layer==from&&indices.bytes()==key_len as usize*4){return Err(Error::new("layer graph index carry parent or width changed"));}
            }
        }
        let h3=self.r4_layer_graph_values.as_ref().expect("actual fixed input Frame").view(stream,Field::MoeInput)?;
        let y=self.mlp_device(stream,layer,&h3,src,false)?;
        // The original strict MoE return orders all previous attention graph work.
        self.r2_history_commit(stream,crate::r2_history::Slot::Mla(layer),&missing)?;
        if layer<77 {self.r4_graph_copy_routed(stream,&y)?;}else{
            let hidden=self.hidden.as_mut().ok_or_else(||Error::new("layer graph final hidden absent"))?;
            elementwise::add_in_place_device(stream,hidden,&y,6144).map_err(kernel)?;
        }
        self.r4_graph_retire_return(stream,layer,y)?;
        if layer==77 {
            let graph=self.r4_layer_graph.as_ref().expect("actual sealed graph family");graph.end(stream)?;
            if graph.observed() {
                graph.drain(stream)?;
                let output=std::path::PathBuf::from(std::env::var_os("IG_MIMO26F_R4_LAYER_GRAPH_FRAME_OUTPUT").ok_or_else(||Error::new("observed Frame image output disappeared"))?);
                let image=unsafe{self.r4_layer_graph_values.as_ref().expect("actual original values Frame").persist_guard_image(stream,&output,self.forward_id,position)}?;
                self.r4_layer_graph_guard_images.push(image);
            }
        }
        Ok(())
    }
    pub(super) fn observe_r4_graph_layer(&mut self,layer:u16,stream:&Stream)->Result<()> {
        if self.r4_layer_graph_config.is_none() || layer<3 {return self.observe_layer(layer,stream);}
        if layer==3 {return Ok(());}
        let snapshot=self.r4_layer_graph_values.as_ref().ok_or_else(||Error::new("layer graph observed Frame absent"))?.view(stream,Field::Snapshot)?;
        self.observe_layer_buffer(layer-1,stream,&snapshot)?;
        if layer==77 {self.observe_layer(layer,stream)?;}
        Ok(())
    }
    pub fn r4_layer_graph_metrics(&self)->serde_json::Value {
        let mut value=self.r4_layer_graph.as_ref().map_or_else(||serde_json::json!({"enabled":false,"requested":self.r4_layer_graph_config.is_some()}),|graph|graph.metrics());
        if let Some(frame)=self.r4_layer_graph_values.as_ref(){value["actual_values_frame"]=frame.metrics();}
        value["complete_guard_images"]=serde_json::json!(self.r4_layer_graph_guard_images);
        value
    }
}
