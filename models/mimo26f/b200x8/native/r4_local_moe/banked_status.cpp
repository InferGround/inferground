// Exact original complete C++ definitions; no inferred layout and no device compilation.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cutlass/numeric_types.h>
namespace mimo26f_r4 {
inline thread_local std::string last_error;
inline void cuda_ok(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct PtrRange {
  uintptr_t first, last;
  PtrRange(const void* pointer,size_t bytes) {
    first=reinterpret_cast<uintptr_t>(pointer);
    if(!first || first%16 || bytes>std::numeric_limits<uintptr_t>::max()-first)
      throw std::invalid_argument("invalid pointer alignment or extent");
    last=first+bytes;
  }
  bool overlaps(const PtrRange& other) const {
    return first<other.last && other.first<last;
  }
  void check_device(int expected) const {
    cudaPointerAttributes attributes{};
    auto status=cudaPointerGetAttributes(&attributes,reinterpret_cast<const void*>(first));
    if(status!=cudaSuccess) {
      auto recorded=cudaGetLastError();
      if(recorded!=cudaSuccess && recorded!=status)
        throw std::runtime_error("unattributed CUDA pointer-query error");
      cuda_ok(status);
    }
    if(attributes.type!=cudaMemoryTypeDevice || attributes.device!=expected)
      throw std::invalid_argument("pointer does not belong to this device");
    CUdeviceptr base=0;size_t bytes=0;
    if(cuMemGetAddressRange(&base,&bytes,static_cast<CUdeviceptr>(first))!=CUDA_SUCCESS)
      throw std::invalid_argument("pointer has no supported cudaMalloc allocation range");
    if(first<base || last-first>bytes || first-base>bytes-(last-first))
      throw std::invalid_argument("tensor extent exceeds its allocation");
  }
};

template<class T> struct PinnedTable {
  T* host=nullptr;
  T* device=nullptr;
  size_t bytes=0;
  explicit PinnedTable(size_t capacity):bytes(capacity*sizeof(T)) {
    static_assert(std::is_trivially_copyable<T>::value,"CUDA metadata must be byte-copyable");
    cuda_ok(cudaMallocHost(reinterpret_cast<void**>(&host),bytes));
    for(size_t i=0;i<capacity;++i)::new (static_cast<void*>(host+i)) T{};
    auto status=cudaMalloc(reinterpret_cast<void**>(&device),bytes);
    if(status!=cudaSuccess) {
      if(cudaFreeHost(host)!=cudaSuccess)std::abort();
      host=nullptr;cuda_ok(status);
    }
  }
  void upload(size_t count,cudaStream_t stream) {
    if(count*sizeof(T)>bytes)throw std::invalid_argument("metadata extent exceeds capacity");
    cuda_ok(cudaMemcpyAsync(device,host,count*sizeof(T),cudaMemcpyHostToDevice,stream));
  }
  ~PinnedTable() {
    // The owning context drains its bound stream before these destructors.
    if(device && cudaFree(device)!=cudaSuccess)std::abort();
    if(host && cudaFreeHost(host)!=cudaSuccess)std::abort();
  }
  PinnedTable(const PinnedTable&)=delete;
  PinnedTable& operator=(const PinnedTable&)=delete;
};

}
namespace mimo26f_r4_device_meta {
using namespace mimo26f_r4;
// Cold shared pointer atlas. All mathematical kernels remain in the original TU.
struct Atlas {
 static constexpr size_t slots=75*32*6;
 int device=-1;cudaStream_t stream;CUcontext context=nullptr;
 std::thread::id owner;uintptr_t* pointers=nullptr;
 std::vector<PtrRange> reads;
 static void admit(cudaStream_t stream,int& device,CUcontext& context) {
  cudaStreamCaptureStatus capture;cuda_ok(cudaStreamIsCapturing(stream,&capture));
  if(capture!=cudaStreamCaptureStatusNone)throw std::invalid_argument("cold atlas operation during capture");
  cuda_ok(cudaGetDevice(&device));int stream_device=-1;unsigned flags=0;
  cuda_ok(cudaStreamGetDevice(stream,&stream_device));cuda_ok(cudaStreamGetFlags(stream,&flags));
  if(stream_device!=device||!(flags&cudaStreamNonBlocking)||cuCtxGetCurrent(&context)!=CUDA_SUCCESS||!context)throw std::invalid_argument("atlas owner stream or context mismatch");
 }
 void check() const {
  if(owner!=std::this_thread::get_id())throw std::invalid_argument("atlas foreign thread");
  int current=-1;cuda_ok(cudaGetDevice(&current));CUcontext now=nullptr;
  if(current!=device||cuCtxGetCurrent(&now)!=CUDA_SUCCESS||now!=context)throw std::invalid_argument("atlas wrong device or context");
 }
 void cold() const {
  if(owner!=std::this_thread::get_id())throw std::invalid_argument("atlas foreign thread");
  cudaStreamCaptureStatus capture;cuda_ok(cudaStreamIsCapturing(stream,&capture));
  if(capture!=cudaStreamCaptureStatusNone)throw std::invalid_argument("cold atlas operation during capture");
  check();
 }
 Atlas(cudaStream_t s,const void* const* values):stream(s),owner(std::this_thread::get_id()) {
  static_assert(sizeof(uintptr_t)==8);admit(stream,device,context);reads.reserve(slots);
  for(size_t i=0;i<slots;i++){reads.emplace_back(values[i],i%2?3072:12582912);reads.back().check_device(device);}
  uintptr_t* pinned=nullptr;
  try {
   cuda_ok(cudaMalloc(&pointers,slots*sizeof(uintptr_t)));cuda_ok(cudaMallocHost(&pinned,slots*sizeof(uintptr_t)));
   for(size_t i=0;i<slots;i++)pinned[i]=reinterpret_cast<uintptr_t>(values[i]);
   cuda_ok(cudaMemcpyAsync(pointers,pinned,slots*sizeof(uintptr_t),cudaMemcpyHostToDevice,stream));
   if(cudaStreamSynchronize(stream)!=cudaSuccess)std::abort();
   if(cudaFreeHost(pinned)!=cudaSuccess)std::abort();pinned=nullptr;
  }catch(...){
   if(cudaStreamSynchronize(stream)!=cudaSuccess)std::abort();
   if(pinned&&cudaFreeHost(pinned)!=cudaSuccess)std::abort();
   if(pointers&&cudaFree(pointers)!=cudaSuccess)std::abort();pointers=nullptr;throw;
  }
 }
 ~Atlas(){
  try{check();}catch(...){std::abort();}
  if(cudaStreamSynchronize(stream)!=cudaSuccess)std::abort();
  if(pointers&&cudaFree(pointers)!=cudaSuccess)std::abort();
 }
};
using AtlasHandle=std::shared_ptr<Atlas>;
inline AtlasHandle* atlas_handle(void* raw) {
 if(!raw)throw std::invalid_argument("null atlas handle");
 auto* handle=static_cast<AtlasHandle*>(raw);
 if(!*handle)throw std::invalid_argument("empty atlas handle");
 return handle;
}

struct Binding {
 const int* prefix;const int* route_status;
 const cutlass::float_e4m3_t* input;const float* scales;
 cutlass::bfloat16_t* output;
 const uintptr_t* atlas;int layer;
};
extern "C" int mimo26f_r4_banked_helper_load(int swap);
extern "C" int mimo26f_r4_banked_helper_launch(int swap,cudaStream_t stream,int groups,int n,int k,int capacity,Binding binding,
 const cutlass::float_e4m3_t* const* weights,const float* const* scales,
 void* problems,void* ap,void* bp,void* asp,void* bsp,void* dp,void* astrides,void* bstrides,void* cstrides,void* las,void* lbs,int* error);
struct ContextBase {
 int groups,n,k,capacity,device;cudaStream_t stream;std::thread::id owner;
 bool bound=false,busy=false,poisoned=false;int* error=nullptr;
 Binding binding{};AtlasHandle atlas;PinnedTable<const cutlass::float_e4m3_t*> weight;
 PinnedTable<const float*> scales;
 ContextBase(int g,int columns,int reduction,int cap,int dev,cudaStream_t s):groups(g),n(columns),k(reduction),capacity(cap),device(dev),stream(s),owner(std::this_thread::get_id()),weight(g),scales(g) {
  cuda_ok(cudaMalloc(&error,16));auto status=cudaMemsetAsync(error,0,16,stream);
  if(cudaStreamSynchronize(stream)!=cudaSuccess)std::abort();
  if(status!=cudaSuccess){if(cudaFree(error)!=cudaSuccess)std::abort();error=nullptr;cuda_ok(status);}
 }
 void check_owner() const {if(owner!=std::this_thread::get_id())throw std::invalid_argument("device metadata foreign thread");int current=-1;cuda_ok(cudaGetDevice(&current));if(current!=device)throw std::invalid_argument("device metadata wrong device");}
 void not_capturing() const {cudaStreamCaptureStatus status;cuda_ok(cudaStreamIsCapturing(stream,&status));if(status!=cudaStreamCaptureStatusNone)throw std::invalid_argument("cold operation during capture");}
 virtual void launch(int layer)=0;
 virtual size_t bytes() const=0;
 virtual std::vector<std::pair<std::string,std::pair<const void*,size_t>>> tables() const=0;
 void finish() {check_owner();not_capturing();auto rc=cudaStreamSynchronize(stream);if(rc!=cudaSuccess){poisoned=true;std::fputs("device metadata completion unknown; abort with owners live\n",stderr);std::abort();}busy=false;int code=0;cuda_ok(cudaMemcpy(&code,error,sizeof(code),cudaMemcpyDeviceToHost));if(code){poisoned=true;throw std::invalid_argument("device metadata status "+std::to_string(code));}}
 virtual ~ContextBase(){if(owner!=std::this_thread::get_id())std::abort();if(cudaStreamSynchronize(stream)!=cudaSuccess)std::abort();if(error&&cudaFree(error)!=cudaSuccess)std::abort();}
};
inline ContextBase* get(void* opaque){if(!opaque)throw std::invalid_argument("null device metadata context");return static_cast<ContextBase*>(opaque);}
}
// Cold-only borrowed status. The actual Context and Atlas remain the owners.
extern "C" int mimo26f_r4_banked_error_span(void* opaque,const void** address,size_t* bytes) {
 using namespace mimo26f_r4_device_meta;
 try {
  if(!address||!bytes)throw std::invalid_argument("missing borrowed banked error output");
  *address=nullptr;*bytes=0;
  auto* c=get(opaque);c->check_owner();c->not_capturing();
  if(!c->bound||c->busy||c->poisoned||!c->atlas||!c->error)
   throw std::invalid_argument("banked error span requires a healthy completed bound context");
  c->atlas->cold();
  *address=c->error;*bytes=16;mimo26f_r4::last_error.clear();return 0;
 }catch(const std::exception& e){mimo26f_r4::last_error=e.what();return 1;}
}

extern "C" const char* mimo26f_r4_banked_error_span_error() noexcept {return mimo26f_r4::last_error.c_str();}
