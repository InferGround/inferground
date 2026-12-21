// Fixed-input model-private layer source. Original mathematical entry points only.
#include "abi.hpp"
#include "rank_kv_geometry.hpp"
#include "normal_entries.hpp"
#include <functional>
#include <algorithm>
#include <sstream>
namespace mimo26f_layer_graph {
using prepared_dense_measurement::Module;
using prepared_dense_measurement::Source;
using prepared_dense_measurement::fatal;
using DenseSpan=mimo26f_r4_dense_ctx::Span;
inline void require(bool ok,const char*message){if(!ok)throw std::invalid_argument(message);}
inline void normal(int result){if(result!=1)throw std::runtime_error("original mathematical C ABI entry refused");}
inline DenseSpan dense_span(Span s){return {s.pointer,s.bytes};}
inline Span slice(Span s,size_t offset,size_t bytes){require(s.pointer&&offset<=s.bytes&&bytes<=s.bytes-offset,"actual parent span extent");return {static_cast<uint8_t*>(s.pointer)+offset,bytes};}
inline void allocation(Span s,size_t bytes,int owner){mimo26f_r4_dense_ctx::allocation(dense_span(s),bytes,owner);}
inline std::string signature(CUgraph graph){
 size_t count=0;DRIVER(cuGraphGetNodes(graph,nullptr,&count));std::vector<CUgraphNode>nodes(count);DRIVER(cuGraphGetNodes(graph,nodes.data(),&count));std::vector<std::string>items;
 for(auto node:nodes){CUgraphNodeType type{};DRIVER(cuGraphNodeGetType(node,&type));if(type==CU_GRAPH_NODE_TYPE_MEMCPY){CUDA_MEMCPY3D copy{};DRIVER(cuGraphMemcpyNodeGetParams(node,&copy));require(copy.srcMemoryType==CU_MEMORYTYPE_DEVICE&&copy.dstMemoryType==CU_MEMORYTYPE_DEVICE&&copy.WidthInBytes==6144*4&&copy.Height==1&&copy.Depth==1,"only the declared snapshot device copy is permitted");items.push_back("observed-snapshot-device-copy-24576");continue;}require(type==CU_GRAPH_NODE_TYPE_KERNEL,"normal source contains an undeclared node type");CUDA_KERNEL_NODE_PARAMS p{};DRIVER(cuGraphKernelNodeGetParams(node,&p));const char*name=nullptr;DRIVER(cuFuncGetName(&name,p.func));require(name,"SDK kernel name missing");std::ostringstream text;text<<name<<':'<<p.gridDimX<<','<<p.gridDimY<<','<<p.gridDimZ<<':'<<p.blockDimX<<','<<p.blockDimY<<','<<p.blockDimZ<<':'<<p.sharedMemBytes;items.push_back(text.str());}
 std::sort(items.begin(),items.end());std::ostringstream out;for(auto&item:items)out<<item<<'\n';size_t edges=0;DRIVER(cuGraphGetEdges(graph,nullptr,nullptr,nullptr,&edges));out<<"edges="<<edges;return out.str();
}
class Capture {
 cudaStream_t stream_;bool active_=false;
public:
 explicit Capture(cudaStream_t stream):stream_(stream){RUNTIME(cudaStreamBeginCapture(stream_,cudaStreamCaptureModeThreadLocal));active_=true;}
 CUgraph end(){CUgraph graph=nullptr;const auto status=cudaStreamEndCapture(stream_,&graph);active_=false;if(status!=cudaSuccess)fatal("normal slice EndCapture",int(status),cudaGetErrorString(status));require(graph,"capture produced no source graph");return graph;}
 ~Capture(){if(active_){CUgraph graph=nullptr;const auto status=cudaStreamEndCapture(stream_,&graph);if(graph)DRIVER(cuGraphDestroy(graph));if(status!=cudaSuccess&&status!=cudaErrorStreamCaptureInvalidated)fatal("exception-safe EndCapture",int(status),cudaGetErrorString(status));}}
};
template<size_t N>class Arguments {
 CUgraphNode node_;CUDA_KERNEL_NODE_PARAMS p_{};std::array<std::array<uint8_t,8>,N>storage_{},baseline_{};std::array<void*,N>pointers_{};std::array<size_t,N>sizes_{};
public:
 Arguments(CUgraphNode node,const std::array<size_t,N>&sizes):node_(node),sizes_(sizes){DRIVER(cuGraphKernelNodeGetParams(node_,&p_));require(p_.func&&p_.kernelParams&&!p_.extra,"actual SDK parameter array required");size_t previous=0;for(size_t i=0;i<N;i++){size_t offset=0,bytes=0;DRIVER(cuFuncGetParamInfo(p_.func,i,&offset,&bytes));require(bytes==sizes_[i]&&bytes<=8&&offset>=previous&&p_.kernelParams[i],"original parameter type/extent changed");previous=offset+bytes;std::memcpy(storage_[i].data(),p_.kernelParams[i],bytes);pointers_[i]=storage_[i].data();}baseline_=storage_;p_.kernelParams=pointers_.data();}
 template<class T>void set(size_t i,T value){require(i<N&&sizeof(T)==sizes_[i],"named argument type mismatch");std::memcpy(storage_[i].data(),&value,sizeof(T));}
 void apply(std::initializer_list<size_t>allowed){for(size_t i=0;i<N;i++){bool permit=false;for(auto index:allowed)permit|=index==i;require(permit||storage_[i]==baseline_[i],"immutable source argument changed");}DRIVER(cuGraphKernelNodeSetParams(node_,&p_));CUDA_KERNEL_NODE_PARAMS actual{};DRIVER(cuGraphKernelNodeGetParams(node_,&actual));require(actual.func==p_.func&&actual.gridDimX==p_.gridDimX&&actual.gridDimY==p_.gridDimY&&actual.gridDimZ==p_.gridDimZ&&actual.blockDimX==p_.blockDimX&&actual.blockDimY==p_.blockDimY&&actual.blockDimZ==p_.blockDimZ&&actual.sharedMemBytes==p_.sharedMemBytes&&actual.kernelParams&&!actual.extra,"updated source descriptor mismatch");for(size_t i=0;i<N;i++)require(std::memcmp(actual.kernelParams[i],storage_[i].data(),sizes_[i])==0,"updated source argument mismatch");}
};
inline CUgraphNode find_kernel(CUgraph graph,const char*name){size_t count=0;DRIVER(cuGraphGetNodes(graph,nullptr,&count));std::vector<CUgraphNode>nodes(count);DRIVER(cuGraphGetNodes(graph,nodes.data(),&count));CUgraphNode found=nullptr;for(auto node:nodes){CUgraphNodeType type{};DRIVER(cuGraphNodeGetType(node,&type));require(type==CU_GRAPH_NODE_TYPE_KERNEL,"captured slice contains nonkernel node");CUDA_KERNEL_NODE_PARAMS p{};DRIVER(cuGraphKernelNodeGetParams(node,&p));const char*actual=nullptr;DRIVER(cuFuncGetName(&actual,p.func));if(actual&&std::string(actual).find(name)!=std::string::npos){require(!found,"duplicate named original kernel");found=node;}}require(found,"named original kernel missing");return found;}
class Family;
class LayerSource {
 Family&owner_;LayerDescriptor layer_;CUgraph graph_=nullptr;std::vector<CUgraph>normal_sources_;std::vector<std::unique_ptr<Source>>dense_sources_;std::vector<CUgraphNode>children_;std::unique_ptr<Arguments<18>>read_;std::unique_ptr<Arguments<9>>past_,current_;std::string signature_;
 void capture(const std::function<void()>&fn);
 void dense(MatrixId matrix,int n,int k);
 CUgraph embedded(size_t child)const{CUgraph graph=nullptr;DRIVER(cuGraphChildGraphNodeGetGraph(children_.at(child),&graph));return graph;}
 void append(CUgraph graph);
public:
 LayerSource(Family&owner,const LayerDescriptor&descriptor);
 void prepare();
 ~LayerSource(){read_.reset();past_.reset();current_.reset();if(graph_)DRIVER(cuGraphDestroy(graph_));dense_sources_.clear();for(auto graph:normal_sources_)DRIVER(cuGraphDestroy(graph));}
 void position(uint32_t position);
 CUgraph graph()const{return graph_;}
 bool full()const{return layer_.full_index>=0;}
 const std::string&shape()const{return signature_;}
 uint32_t layer()const{return layer_.layer;}
};
class Family {
public:
 CreateDescriptor config;cudaStream_t stream;Module module;
private:
 struct Root{CUgraph graph=nullptr;CUgraphNode child=nullptr;CUgraphExec exec=nullptr;std::string shape;};
 std::array<std::unique_ptr<LayerSource>,74>sources_{};std::array<Root,2>roots_{};uint64_t steps_=0,launches_=0,updates_=0;uint32_t position_=0,next_layer_=0;bool sealed_=false,pending_=false,step_active_=false,poisoned_=false;std::thread::id thread_=std::this_thread::get_id();
public:
 explicit Family(const CreateDescriptor&descriptor):config(descriptor),stream(static_cast<cudaStream_t>(descriptor.stream)),module(descriptor.original_dense_image){
  require(config.abi==1&&config.reserved==0&&config.owner>=0&&config.owner<8&&config.observed<=1&&(config.prefix_rows==3||config.prefix_rows==32||config.prefix_rows==64),"unsupported explicit cold layer graph descriptor");scope();require(config.scratch.bytes==kRoleBytes&&config.hidden.bytes==6144*4&&config.cos_heads.bytes==64*64*4&&config.sin_heads.bytes==64*64*4&&config.indices.bytes==128*4&&config.valid.bytes==4&&config.borrowed_reader_event,"cold physical backing extent changed");
  for(auto span:{config.scratch,config.hidden,config.cos_heads,config.sin_heads,config.indices})allocation(span,span.bytes,config.owner);
  cudaPointerAttributes attributes{};RUNTIME(cudaPointerGetAttributes(&attributes,config.valid.pointer));require(attributes.type==cudaMemoryTypeDevice&&attributes.device==config.owner,"actual valid backing device mismatch");
  auto&kv=config.kv;require(actual_rank_kv_geometry(kv,config.owner),"actual BF16 checkpoint KV geometry changed");allocation(kv.blocks,size_t(kv.blocks_count)*kv.block_bytes,config.owner);allocation(kv.table,8*8*4,config.owner);allocation(kv.params,16,config.owner);
 }
 void fail(){poisoned_=true;}
 void healthy()const{require(!poisoned_,"failed layer graph family cannot be reused");}
 void scope()const{module.scope();require(thread_==std::this_thread::get_id()&&config.owner==module.builder.owner&&stream,"actual layer graph owner changed");cudaStreamCaptureStatus status{};RUNTIME(cudaStreamIsCapturing(stream,&status));require(status==cudaStreamCaptureStatusNone,"layer graph control refuses capture");int device=-1;RUNTIME(cudaStreamGetDevice(stream,&device));require(device==config.owner,"actual compute stream device changed");unsigned flags=0;RUNTIME(cudaStreamGetFlags(stream,&flags));require(flags&cudaStreamNonBlocking,"actual compute stream must be nonblocking");}
 Span field(Field f)const{auto p=kLayout.at(size_t(f));return slice(config.scratch,p.offset,p.bytes);}
 float*f(Field f)const{return static_cast<float*>(field(f).pointer);}
 uint8_t*b(Field f)const{return static_cast<uint8_t*>(field(f).pointer);}
 uint16_t*h(Field f)const{return static_cast<uint16_t*>(field(f).pointer);}
 void quant(Field input,uint32_t width){normal(mimo26f_act_quant_f32_dynamic(stream,f(input),b(Field::LinearFp8),f(Field::LinearScale),1,width,0));}
 void widen(Field output,size_t width){normal(mimo26f_r4_group_widen_captured(stream,field(Field::LinearBf16).pointer,field(output).pointer,width));}
 void norm(const float*input,Span weight,Field output,uint32_t width,float epsilon){normal(mimo26f_rms_norm(stream,input,static_cast<float*>(weight.pointer),f(output),1,width,epsilon));}
 void add_source(const LayerDescriptor&descriptor){scope();require(!sealed_&&descriptor.layer>=4&&descriptor.layer<78&&!sources_[descriptor.layer-4],"duplicate/out-of-range cold layer source");sources_[descriptor.layer-4]=std::make_unique<LayerSource>(*this,descriptor);sources_[descriptor.layer-4]->prepare();}
 void seal(){scope();require(!sealed_,"family already sealed");for(const auto&source:sources_)require(bool(source),"all 74 original layer sources required");for(unsigned kind=0;kind<2;kind++){LayerSource*first=nullptr;for(auto&source:sources_)if(unsigned(source->full())==kind){if(!first)first=source.get();else require(first->shape()==source->shape(),"per-kind actual source topology differs");}require(first,"full and reused source kinds required");auto&root=roots_[kind];root.shape=first->shape();DRIVER(cuGraphCreate(&root.graph,0));DRIVER(cuGraphAddChildGraphNode(&root.child,root.graph,nullptr,0,first->graph()));DRIVER(cuGraphInstantiateWithFlags(&root.exec,root.graph,0));DRIVER(cuGraphUpload(root.exec,stream));}DRIVER(cuStreamSynchronize(stream));sealed_=true;}
 void ready(){scope();if(pending_){auto status=cudaEventQuery(static_cast<cudaEvent_t>(config.borrowed_reader_event));require(status==cudaSuccess,"original graph reader is still pending; no fixed-input reuse");pending_=false;}}
 void begin(uint32_t position,Span initial_moe){ready();require(sealed_&&!step_active_&&position>=config.prefix_rows&&position<128&&initial_moe.bytes==6144*4,"invalid step begin");allocation(initial_moe,6144*4,config.owner);RUNTIME(cudaMemcpyAsync(field(Field::MoeInput).pointer,initial_moe.pointer,6144*4,cudaMemcpyDeviceToDevice,stream));position_=position;next_layer_=4;step_active_=true;steps_++;}
 void launch(uint32_t layer){ready();require(step_active_&&layer==next_layer_&&layer<78,"layer order changed");auto&source=*sources_.at(layer-4);source.position(position_);auto&root=roots_[unsigned(source.full())];require(source.shape()==root.shape,"hot source topology changed");DRIVER(cuGraphExecChildGraphNodeSetParams(root.exec,root.child,source.graph()));updates_++;DRIVER(cuGraphLaunch(root.exec,stream));RUNTIME(cudaEventRecord(static_cast<cudaEvent_t>(config.borrowed_reader_event),stream));pending_=true;launches_++;next_layer_++;}
 void end(){ready();require(step_active_&&next_layer_==78,"incomplete 74-layer graph step");step_active_=false;}
 void drain(){scope();DRIVER(cuStreamSynchronize(stream));pending_=false;}
 uint64_t launches()const{return launches_;}uint64_t updates()const{return updates_;}uint64_t steps()const{return steps_;}
 ~Family(){drain();for(auto&root:roots_){if(root.exec)DRIVER(cuGraphExecDestroy(root.exec));if(root.graph)DRIVER(cuGraphDestroy(root.graph));}for(auto&source:sources_)source.reset();}
};
void LayerSource::append(CUgraph graph){CUgraphNode node=nullptr;DRIVER(cuGraphAddChildGraphNode(&node,graph_,children_.empty()?nullptr:&children_.back(),children_.empty()?0:1,graph));children_.push_back(node);}
void LayerSource::capture(const std::function<void()>&fn){Capture capture(owner_.stream);fn();CUgraph graph=capture.end();normal_sources_.push_back(graph);append(graph);signature_+=signature(graph)+"\n";}
void LayerSource::dense(MatrixId id,int n,int k){auto&matrix=layer_.matrices[size_t(id)];auto source=std::make_unique<Source>(owner_.module,owner_.stream,n,k,dense_span(owner_.field(Field::LinearFp8)),dense_span(matrix.weight),dense_span(owner_.field(Field::LinearScale)),dense_span(matrix.scale),dense_span(owner_.field(Field::LinearBf16)));append(source->graph());signature_+="dense:"+std::to_string(n)+":"+std::to_string(k)+"\n";dense_sources_.push_back(std::move(source));}
LayerSource::LayerSource(Family&owner,const LayerDescriptor&descriptor):owner_(owner),layer_(descriptor){normal_sources_.reserve(10);dense_sources_.reserve(9);children_.reserve(19);DRIVER(cuGraphCreate(&graph_,0));}
void LayerSource::prepare(){
 auto&c=owner_.config;auto&kv=c.kv;auto s=owner_.stream;auto F=[&](Field field){return owner_.f(field);};auto B=[&](Field field){return owner_.b(field);};auto H=[&](Field field){return owner_.h(field);};auto ptr=[](Span span){return static_cast<float*>(span.pointer);};
 require(layer_.layer>=4&&layer_.layer<78&&layer_.full_index>=-1&&layer_.full_index<21,"actual source layer identity");
 for(auto span:{layer_.history_keys,layer_.history_values}){require(span.bytes==128*64*256*4,"actual full history slab required");allocation(span,span.bytes,c.owner);}
 for(auto span:{layer_.input_norm,layer_.post_norm})allocation(span,6144*4,c.owner);allocation(layer_.qa_norm,2048*4,c.owner);allocation(layer_.kv_norm,512*4,c.owner);
 if(full()){allocation(layer_.index_wk,128*6144*4,c.owner);allocation(layer_.index_norm,128*4,c.owner);allocation(layer_.index_bias,128*4,c.owner);}
 // All lazy original functions are loaded on private scratch before capture.
 owner_.quant(Field::HiddenWarm,6144);owner_.widen(Field::Qa,2048);
 normal(mimo26f_swiglu(s,F(Field::SharedGate),F(Field::SharedUp),F(Field::SharedActivation),2048));normal(mimo26f_add_in_place(s,F(Field::HiddenWarm),F(Field::MoeInput),6144));
 owner_.norm(F(Field::HiddenWarm),layer_.input_norm,Field::H1,6144,c.rms_epsilon);
 normal(mimo26f_rope_interleaved(s,F(Field::Kva),ptr(c.cos_heads),ptr(c.sin_heads),1,576,512));
 normal(mimo26f_narrow_f32_bf16(s,F(Field::Kpass),H(Field::Payload),512));normal(mimo26f_fill_f32(s,F(Field::IndexRow),1,1));
 const auto&warm=owner_.field(Field::WarmBlock);const auto*table=reinterpret_cast<const unsigned*>(B(Field::WarmTable));const auto*params=reinterpret_cast<const unsigned*>(B(Field::WarmParams));
 normal(mimo26f_kv_write_mla_params(s,static_cast<unsigned char*>(warm.pointer),table,8,1,95316,89856,1152,1024,0,128,78,1,params,layer_.layer,B(Field::Payload),nullptr,B(Field::RotBf16)));
 normal(mimo26f_kv_read_mla(s,static_cast<const unsigned char*>(warm.pointer),table,8,1,95316,89856,1152,1024,0,128,78,1,unsigned(c.owner),layer_.layer,0,B(Field::HistoryPass),nullptr,B(Field::HistoryRot)));
 normal(mimo26f_concat_k_nope_rot(s,F(Field::Expanded),F(Field::HistoryRoped),F(Field::WarmKeys),F(Field::WarmValues),1,64,192,64,256));
 normal(mimo26f_sparse_mla(s,F(Field::Q),F(Field::WarmKeys),F(Field::WarmValues),reinterpret_cast<const uint32_t*>(B(Field::WarmIndices)),reinterpret_cast<const uint32_t*>(B(Field::WarmParams)+8),F(Field::Attention),1,1,1,64,256,256));
 if(full()){normal(mimo26f_r4_indexer_prepare_k(s,F(Field::HiddenWarm),ptr(layer_.index_wk),ptr(layer_.index_norm),ptr(layer_.index_bias),F(Field::IndexK),1,6144));normal(mimo26f_kv_write_indexer_params(s,B(Field::WarmBlock),table,8,1,95316,89856,260,21,1,params,unsigned(layer_.full_index),B(Field::IndexRow)));}
 DRIVER(cuStreamSynchronize(s));
 capture([&]{owner_.quant(Field::MoeInput,6144);});dense(MatrixId::SharedGate,2048,6144);
 capture([&]{owner_.widen(Field::SharedGate,2048);owner_.quant(Field::MoeInput,6144);});dense(MatrixId::SharedUp,2048,6144);
 capture([&]{owner_.widen(Field::SharedUp,2048);normal(mimo26f_swiglu(s,F(Field::SharedGate),F(Field::SharedUp),F(Field::SharedActivation),2048));owner_.quant(Field::SharedActivation,2048);});dense(MatrixId::SharedDown,6144,2048);
 capture([&]{owner_.widen(Field::SharedOutput,6144);normal(mimo26f_add_in_place(s,F(Field::Routed),F(Field::SharedOutput),6144));normal(mimo26f_add_in_place(s,ptr(c.hidden),F(Field::Routed),6144));if(c.observed)RUNTIME(cudaMemcpyAsync(owner_.field(Field::Snapshot).pointer,c.hidden.pointer,6144*4,cudaMemcpyDeviceToDevice,s));owner_.norm(ptr(c.hidden),layer_.input_norm,Field::H1,6144,c.rms_epsilon);owner_.quant(Field::H1,6144);});dense(MatrixId::Qa,2048,6144);
 capture([&]{owner_.widen(Field::Qa,2048);owner_.norm(F(Field::Qa),layer_.qa_norm,Field::QResid,2048,1e-6f);owner_.quant(Field::H1,6144);});dense(MatrixId::Kva,576,6144);
 capture([&]{owner_.widen(Field::Kva,576);owner_.norm(F(Field::Kva),layer_.kv_norm,Field::Kpass,512,1e-6f);normal(mimo26f_rope_interleaved(s,F(Field::Kva),ptr(c.cos_heads),ptr(c.sin_heads),1,576,512));normal(mimo26f_narrow_f32_bf16(s,F(Field::Kpass),H(Field::Payload),512));normal(mimo26f_narrow_f32_bf16(s,F(Field::Kva)+512,H(Field::RotBf16),64));normal(mimo26f_kv_write_mla_params(s,static_cast<unsigned char*>(kv.blocks.pointer),static_cast<const unsigned*>(kv.table.pointer),kv.table_stride,kv.blocks_count,kv.block_bytes,kv.mla_region_bytes,1152,kv.pass_bytes,kv.scale_bytes,kv.rot_bytes,kv.layers,kv.block_tokens,static_cast<const unsigned*>(kv.params.pointer),layer_.layer,B(Field::Payload),nullptr,B(Field::RotBf16)));owner_.quant(Field::QResid,2048);});dense(MatrixId::Qb,16384,2048);
 capture([&]{owner_.widen(Field::Q,16384);normal(mimo26f_rope_interleaved(s,F(Field::Q),ptr(c.cos_heads),ptr(c.sin_heads),64,256,192));if(full()){normal(mimo26f_r4_indexer_prepare_k(s,F(Field::H1),ptr(layer_.index_wk),ptr(layer_.index_norm),ptr(layer_.index_bias),F(Field::IndexK),1,6144));normal(mimo26f_rope_interleaved(s,F(Field::IndexK),ptr(c.cos_heads),ptr(c.sin_heads),1,128,0));normal(mimo26f_narrow_f32_bf16(s,F(Field::IndexK),H(Field::IndexRow),128));normal(mimo26f_fill_f32(s,reinterpret_cast<float*>(B(Field::IndexRow)+256),1,1));normal(mimo26f_kv_write_indexer_params(s,static_cast<unsigned char*>(kv.blocks.pointer),static_cast<const unsigned*>(kv.table.pointer),kv.table_stride,kv.blocks_count,kv.block_bytes,kv.mla_region_bytes,kv.row_bytes,kv.full_layers,kv.block_tokens,static_cast<const unsigned*>(kv.params.pointer),unsigned(layer_.full_index),B(Field::IndexRow)));}normal(mimo26f_kv_read_mla(s,static_cast<const unsigned char*>(kv.blocks.pointer),static_cast<const unsigned*>(kv.table.pointer),kv.table_stride,kv.blocks_count,kv.block_bytes,kv.mla_region_bytes,1152,kv.pass_bytes,kv.scale_bytes,kv.rot_bytes,kv.layers,kv.block_tokens,kv.request,layer_.layer,0,B(Field::HistoryPass),nullptr,B(Field::HistoryRot)));normal(mimo26f_r4_group_widen_captured(s,B(Field::HistoryPass),F(Field::HistoryLatent),512));normal(mimo26f_r4_group_widen_captured(s,B(Field::HistoryRot),F(Field::HistoryRoped),64));owner_.quant(Field::HistoryLatent,512);});dense(MatrixId::Kvb,28672,512);
 capture([&]{owner_.widen(Field::Expanded,28672);normal(mimo26f_concat_k_nope_rot(s,F(Field::Expanded),F(Field::HistoryRoped),ptr(layer_.history_keys),ptr(layer_.history_values),1,64,192,64,256));owner_.quant(Field::Kpass,512);});dense(MatrixId::Kvb,28672,512);
 capture([&]{owner_.widen(Field::Expanded,28672);normal(mimo26f_concat_k_nope_rot(s,F(Field::Expanded),F(Field::Kva)+512,ptr(layer_.history_keys),ptr(layer_.history_values),1,64,192,64,256));normal(mimo26f_sparse_mla(s,F(Field::Q),ptr(layer_.history_keys),ptr(layer_.history_values),static_cast<uint32_t*>(c.indices.pointer),static_cast<uint32_t*>(c.valid.pointer),F(Field::Attention),1,128,128,64,256,256));owner_.quant(Field::Attention,16384);});dense(MatrixId::Output,6144,16384);
 capture([&]{owner_.widen(Field::OutputProjection,6144);normal(mimo26f_add_in_place(s,ptr(c.hidden),F(Field::OutputProjection),6144));owner_.norm(ptr(c.hidden),layer_.post_norm,Field::MoeInput,6144,c.rms_epsilon);});
 require(children_.size()==19&&normal_sources_.size()==10&&dense_sources_.size()==9,"actual source work conservation");
 // Capture embeds real child clones; update the clones owned by this LayerSource.
 read_=std::make_unique<Arguments<18>>(find_kernel(embedded(12),"mimo26f_kv_read_mla_kernel"),std::array<size_t,18>{8,8,4,4,8,8,4,4,4,4,4,4,4,4,8,8,8,4});
 past_=std::make_unique<Arguments<9>>(find_kernel(embedded(14),"mimo26f_concat_k_nope_rot_kernel"),std::array<size_t,9>{8,8,8,8,4,4,4,4,4});
 current_=std::make_unique<Arguments<9>>(find_kernel(embedded(16),"mimo26f_concat_k_nope_rot_kernel"),std::array<size_t,9>{8,8,8,8,4,4,4,4,4});
}
void LayerSource::position(uint32_t position){require(position>0&&position<128,"bounded current history position required");read_->set(13,position-1);read_->apply({13});auto*past_key=static_cast<float*>(slice(layer_.history_keys,size_t(position-1)*65536,65536).pointer);auto*past_value=static_cast<float*>(slice(layer_.history_values,size_t(position-1)*65536,65536).pointer);past_->set(2,past_key);past_->set(3,past_value);past_->apply({2,3});auto*key=static_cast<float*>(slice(layer_.history_keys,size_t(position)*65536,65536).pointer);auto*value=static_cast<float*>(slice(layer_.history_values,size_t(position)*65536,65536).pointer);current_->set(2,key);current_->set(3,value);current_->apply({2,3});}
static thread_local std::string error_text;
template<class F>int boundary(F&&function){try{function();error_text.clear();return 0;}catch(const std::exception&error){error_text=error.what();return 1;}}
template<class F>int owned(void*opaque,F&&function){return boundary([&]{require(opaque,"family absent");auto&owner=*static_cast<Family*>(opaque);try{owner.healthy();function(owner);}catch(...){owner.fail();throw;}});}
}
extern "C" const char*mimo26f_r4_layer_error(){return mimo26f_layer_graph::error_text.c_str();}
extern "C" int mimo26f_r4_layer_create(const mimo26f_layer_graph::CreateDescriptor*descriptor,void**output){using namespace mimo26f_layer_graph;return boundary([&]{require(descriptor&&output&&!(*output),"create requires empty retained output owner");*output=new Family(*descriptor);});}
extern "C" int mimo26f_r4_layer_add(void*opaque,const mimo26f_layer_graph::LayerDescriptor*descriptor){using namespace mimo26f_layer_graph;return owned(opaque,[&](Family&owner){require(descriptor,"source descriptor absent");owner.add_source(*descriptor);});}
extern "C" int mimo26f_r4_layer_seal(void*opaque){using namespace mimo26f_layer_graph;return owned(opaque,[&](Family&owner){owner.seal();});}
extern "C" int mimo26f_r4_layer_begin(void*opaque,uint32_t position,mimo26f_layer_graph::Span initial_moe){using namespace mimo26f_layer_graph;return owned(opaque,[&](Family&owner){owner.begin(position,initial_moe);});}
extern "C" int mimo26f_r4_layer_launch(void*opaque,uint32_t layer){using namespace mimo26f_layer_graph;return owned(opaque,[&](Family&owner){owner.launch(layer);});}
extern "C" int mimo26f_r4_layer_end(void*opaque){using namespace mimo26f_layer_graph;return owned(opaque,[&](Family&owner){owner.end();});}
extern "C" int mimo26f_r4_layer_drain(void*opaque){using namespace mimo26f_layer_graph;return boundary([&]{require(opaque,"family absent");static_cast<Family*>(opaque)->drain();});}
extern "C" int mimo26f_r4_layer_destroy(void*opaque){using namespace mimo26f_layer_graph;return boundary([&]{require(opaque,"family absent");auto*family=static_cast<Family*>(opaque);family->drain();delete family;});}
extern "C" uint64_t mimo26f_r4_layer_launches(void*opaque){return opaque?static_cast<mimo26f_layer_graph::Family*>(opaque)->launches():0;}
extern "C" uint64_t mimo26f_r4_layer_updates(void*opaque){return opaque?static_cast<mimo26f_layer_graph::Family*>(opaque)->updates():0;}
extern "C" uint64_t mimo26f_r4_layer_steps(void*opaque){return opaque?static_cast<mimo26f_layer_graph::Family*>(opaque)->steps():0;}
