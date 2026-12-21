// CPU-host graph preparation through the selected official CUTLASS host adapter.
// Mathematical code is loaded only from the complete original qualified cubin.
#include "original_entry.hpp"
#include <fstream>
#include <memory>
#include <type_traits>
static_assert(std::is_same<CUgraph,cudaGraph_t>::value,"SDK graph handles must be identical");
static_assert(std::is_same<CUgraphExec,cudaGraphExec_t>::value,"SDK executable handles must be identical");
static_assert(std::is_same<CUstream,cudaStream_t>::value,"SDK stream handles must be identical");
static_assert(mimo26f_r4_dense_ctx::Gemm::kEnableCudaHostAdapter,"Official host adapter must be selected");
static_assert(sizeof(mimo26f_r4_dense_ctx::Kernel::Params)==1536,"Original actual kernel parameter extent");
static_assert(alignof(mimo26f_r4_dense_ctx::Kernel::Params)==128,"Original typed parameter alignment");
namespace prepared_dense_measurement {
using namespace mimo26f_r4_dense_ctx;
[[noreturn]] inline void fatal(const char*api,int code,const char*message){std::fprintf(stderr,"PREPARED_FAIL %s %d %s; abort with actual owners alive\n",api,code,message?message:"");std::fflush(stderr);std::abort();}
inline void runtime(cudaError_t code,const char*api){if(code!=cudaSuccess)fatal(api,int(code),cudaGetErrorString(code));}
inline void driver(CUresult code,const char*api){if(code!=CUDA_SUCCESS){const char*message=nullptr;cuGetErrorString(code,&message);fatal(api,int(code),message);}}
#define RUNTIME(expr) prepared_dense_measurement::runtime((expr),#expr)
#define DRIVER(expr) prepared_dense_measurement::driver((expr),#expr)
inline uint64_t fingerprint(const void*raw,size_t bytes){const auto*p=static_cast<const uint8_t*>(raw);uint64_t h=0xcbf29ce484222325ULL;for(size_t i=0;i<bytes;i++)h=(h^p[i])*0x100000001b3ULL;return h;}
inline std::vector<uint8_t> read_image(const char*path){std::ifstream f(path,std::ios::binary);if(!f)fatal("read original image",1,path);std::vector<uint8_t>raw((std::istreambuf_iterator<char>(f)),std::istreambuf_iterator<char>());if(raw.size()!=original_dense_image::image_bytes||fingerprint(raw.data(),raw.size())!=original_dense_image::image_fnv)fatal("complete original image identity",1,path);return raw;}
class Module {
 std::vector<uint8_t>image_;
 CUcontext context_=nullptr;
 std::thread::id thread_=std::this_thread::get_id();
public:
 Context builder;
 CUmodule module=nullptr;
 CUfunction function=nullptr;
 explicit Module(const char*image):image_(read_image(image)){
  DRIVER(cuCtxGetCurrent(&context_));if(!context_)fatal("actual primary context",1,"");
  DRIVER(cuModuleLoadData(&module,image_.data()));DRIVER(cuModuleGetFunction(&function,module,original_dense_image::kernel_name));DRIVER(cuFuncLoad(function));
  size_t offset=0,bytes=0;DRIVER(cuFuncGetParamInfo(function,0,&offset,&bytes));if(offset!=0||bytes!=sizeof(Kernel::Params))fatal("actual kernel parameter metadata",1,"");
  DRIVER(cuFuncSetAttribute(function,CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,int(Kernel::SharedStorageSize)));
 }
 void scope()const{int current=-1;CUcontext context=nullptr;RUNTIME(cudaGetDevice(&current));DRIVER(cuCtxGetCurrent(&context));if(current!=builder.owner||context!=context_||thread_!=std::this_thread::get_id())fatal("actual module owner context/thread",1,"");}
 ~Module(){scope();if(module)DRIVER(cuModuleUnload(module));}
 Module(const Module&)=delete;Module&operator=(const Module&)=delete;
};
class Sink final:public cutlass::CudaHostAdapter {
 Module&module_;CUgraph graph_;CUgraphNode*node_;const Kernel::Params*params_;cudaStream_t stream_;
public:
 mutable unsigned calls=0;
 Sink(Module&m,CUgraph graph,CUgraphNode*node,const Kernel::Params*params,cudaStream_t stream):module_(m),graph_(graph),node_(node),params_(params),stream_(stream){}
 CUresult tensorMapEncodeIm2col(CUtensorMap*t,CUtensorMapDataType type,cuuint32_t rank,void*address,const cuuint64_t*dims,const cuuint64_t*strides,const int*lower,const int*upper,cuuint32_t channels,cuuint32_t pixels,const cuuint32_t*elements,CUtensorMapInterleave interleave,CUtensorMapSwizzle swizzle,CUtensorMapL2promotion promotion,CUtensorMapFloatOOBfill fill)const override{return cuTensorMapEncodeIm2col(t,type,rank,address,dims,strides,lower,upper,channels,pixels,elements,interleave,swizzle,promotion,fill);}
 CUresult tensorMapEncodeTiled(CUtensorMap*t,CUtensorMapDataType type,cuuint32_t rank,void*address,const cuuint64_t*dims,const cuuint64_t*strides,const cuuint32_t*box,const cuuint32_t*elements,CUtensorMapInterleave interleave,CUtensorMapSwizzle swizzle,CUtensorMapL2promotion promotion,CUtensorMapFloatOOBfill fill)const override{return cuTensorMapEncodeTiled(t,type,rank,address,dims,strides,box,elements,interleave,swizzle,promotion,fill);}
 CUresult tensorMapReplaceAddress(CUtensorMap*t,void*address)const override{return cuTensorMapReplaceAddress(t,address);}
 cutlass::Status memsetDeviceImpl(void*,const void*,size_t,size_t,cudaStream_t)const override{fatal("unexpected workspace memset in original zero-workspace kernel",1,"");}
 cutlass::Status query_occupancy(int32_t*sms,int32_t*active,int32_t index,int32_t threads,int32_t shared)const override{
  if(!sms||!active||index!=0)return cutlass::Status::kErrorInternal;*sms=module_.builder.sms;int count=0;const auto code=cuOccupancyMaxActiveBlocksPerMultiprocessor(&count,module_.function,threads,shared);if(code!=CUDA_SUCCESS)return cutlass::Status::kErrorInternal;*active=count;return cutlass::Status::kSuccess;
 }
 cutlass::Status launch(dim3 grid,dim3 block,size_t shared,cudaStream_t stream,void**arguments,int32_t index)const override{
  module_.scope();if(index!=0||stream!=stream_||!arguments||arguments[0]!=params_||calls!=0||shared!=size_t(Kernel::SharedStorageSize))fatal("official adapter actual launch contract",1,"");
  CUDA_KERNEL_NODE_PARAMS p{};p.func=module_.function;p.gridDimX=grid.x;p.gridDimY=grid.y;p.gridDimZ=grid.z;p.blockDimX=block.x;p.blockDimY=block.y;p.blockDimZ=block.z;p.sharedMemBytes=unsigned(shared);p.kernelParams=arguments;
  DRIVER(cuGraphAddKernelNode(node_,graph_,nullptr,0,&p));CUDA_KERNEL_NODE_PARAMS actual{};DRIVER(cuGraphKernelNodeGetParams(*node_,&actual));
  if(actual.func!=p.func||actual.gridDimX!=p.gridDimX||actual.gridDimY!=p.gridDimY||actual.gridDimZ!=p.gridDimZ||actual.blockDimX!=p.blockDimX||actual.blockDimY!=p.blockDimY||actual.blockDimZ!=p.blockDimZ||actual.sharedMemBytes!=p.sharedMemBytes||!actual.kernelParams||actual.extra||std::memcmp(actual.kernelParams[0],params_,sizeof(Kernel::Params))!=0)fatal("actual SDK node parameters",1,"");
  calls++;return cutlass::Status::kSuccess;
 }
 cutlass::Status launch(dim3,dim3,dim3,size_t,cudaStream_t,void**,int32_t)const override{return cutlass::Status::kErrorInternal;}
 cutlass::Status launch(dim3,dim3,dim3,dim3,size_t,cudaStream_t,void**,int32_t)const override{return cutlass::Status::kErrorInternal;}
};
class Source {
 Module&module_;cudaStream_t stream_;Kernel::Params params_{};CUgraph graph_=nullptr;CUgraphNode node_=nullptr;
public:
 Source(Module&module,cudaStream_t stream,int n,int k,Span a,Span b,Span sa,Span sb,Span output):module_(module),stream_(stream){
  module_.scope();auto&ctx=module_.builder;ctx.identity();if(!geometry(1,n,k)||!stream)fatal("original checkpoint geometry and caller",1,"");
  cudaStreamCaptureStatus capture{};RUNTIME(cudaStreamIsCapturing(stream,&capture));if(capture!=cudaStreamCaptureStatusNone)fatal("prepare outside capture",1,"");int owner=-1;RUNTIME(cudaStreamGetDevice(stream,&owner));unsigned flags=0;RUNTIME(cudaStreamGetFlags(stream,&flags));if(owner!=ctx.owner||!(flags&cudaStreamNonBlocking))fatal("actual nonblocking caller",1,"");
  const size_t mn=size_t(n),kk=size_t(k);allocation(a,kk,ctx.owner);allocation(b,mn*kk,ctx.owner);allocation(sa,(kk/128)*4,ctx.owner);allocation(sb,((mn+127)/128)*(kk/128)*4,ctx.owner);allocation(output,mn*2,ctx.owner);for(const auto read:{a,b,sa,sb})if(overlap(read,output))fatal("original nonoverlap contract",1,"");
  auto args=ctx.arguments(1,n,k,a,b,sa,sb,output);cutlass_check(Gemm::can_implement(args));if(Gemm::get_workspace_size(args)!=0)fatal("original zero workspace",1,"");params_=Kernel::to_underlying_arguments(args,nullptr);
  DRIVER(cuGraphCreate(&graph_,0));Sink sink(module_,graph_,&node_,&params_,stream_);cutlass_check(Gemm::run(params_,stream_,&sink,false));if(sink.calls!=1)fatal("one actual original kernel node",1,"");size_t nodes=0;DRIVER(cuGraphGetNodes(graph_,nullptr,&nodes));if(nodes!=1)fatal("actual prepared source graph topology",1,"");

 }
 CUgraph graph()const{module_.scope();return graph_;}
 const Kernel::Params&params()const{return params_;}
 Module&owner()const{return module_;}
 ~Source(){module_.scope();if(graph_)DRIVER(cuGraphDestroy(graph_));}
 Source(const Source&)=delete;Source&operator=(const Source&)=delete;
};
}
