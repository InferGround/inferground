// Standalone persistent FP32 adapter, based on the qualified f1bddf5d component.
// Valid projection arithmetic and ordered warp-selection arithmetic are retained.
#include "r334b-router-abi.h"
#include <library_types.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <dlfcn.h>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

extern "C" int prototype_router_select(cudaStream_t,const float*,float*,const float*,float*,uint32_t*,int);
namespace {
constexpr size_t WORKSPACE=16u<<10,SCRATCH=64u<<10;
enum Stage:uint32_t {OK=0,ARGUMENT=1,HANDLE=2,THREAD=3,DEVICE=4,CAPTURE=5,POISONED=6,CALLER_CAPACITY=7,OVERLAP=8,CONFIGURATION=9,LIBRARY=10,SYMBOL=11,
    GET_DEVICE=20,CREATE_STREAM=21,CREATE_HANDLE=22,SET_STREAM=23,ALLOCATE_WORKSPACE=24,SET_WORKSPACE=25,ALLOCATE_SCRATCH=26,CREATE_INPUT=27,CREATE_OUTPUT=28,
    QUERY_CALLER=30,QUERY_PRIVATE=31,RECORD_INPUT=32,WAIT_INPUT=33,PROJECT=34,SELECT=35,RECORD_OUTPUT=36,WAIT_OUTPUT=37,COUNTER_OVERFLOW=38};
struct Failure {RouterError error;};
[[noreturn]]void reject(Stage stage){throw Failure{RouterError{stage,0,0,0}};}
void cuda_check(cudaError_t rc,Stage stage){if(rc!=cudaSuccess)throw Failure{RouterError{stage,int32_t(rc),0,0}};}
void blas_check(cublasStatus_t rc,Stage stage){if(rc!=CUBLAS_STATUS_SUCCESS)throw Failure{RouterError{stage,0,int32_t(rc),0}};}
[[noreturn]]void abort_api(const char* api,int rc){std::fprintf(stderr,"router-prototype: completion or retirement unknown at %s rc=%d; aborting with actual owners live\n",api,rc);std::fflush(stderr);std::abort();}
void release_check(cudaError_t rc,const char* api){if(rc!=cudaSuccess)abort_api(api,int(rc));}
template<class T>T symbol(void* library,const char* name){
    dlerror();void* value=dlsym(library,name);if(!value||dlerror())reject(SYMBOL);
    T result;static_assert(sizeof(result)==sizeof(value));std::memcpy(&result,&value,sizeof(value));return result;
}
struct Blas {
    void* library=nullptr;
    decltype(&cublasCreate_v2) create=nullptr;
    decltype(&cublasDestroy_v2) destroy=nullptr;
    decltype(&cublasSetStream_v2) stream=nullptr;
    decltype(&cublasSetWorkspace_v2) workspace=nullptr;
    using Gemm=cublasStatus_t(*)(cublasHandle_t,cublasOperation_t,cublasOperation_t,int,int,int,const void*,const void*,cudaDataType_t,int,const void*,cudaDataType_t,int,const void*,void*,cudaDataType_t,int,cublasComputeType_t,cublasGemmAlgo_t);
    Gemm gemm=nullptr;
    explicit Blas(const char* path){
        library=dlopen(path,RTLD_NOW|RTLD_LOCAL);if(!library)reject(LIBRARY);
        try{create=symbol<decltype(create)>(library,"cublasCreate_v2");destroy=symbol<decltype(destroy)>(library,"cublasDestroy_v2");stream=symbol<decltype(stream)>(library,"cublasSetStream_v2");workspace=symbol<decltype(workspace)>(library,"cublasSetWorkspace_v2");gemm=symbol<Gemm>(library,"cublasGemmEx");}
        catch(...){if(dlclose(library))abort_api("dlclose failed construction",-1);library=nullptr;throw;}
    }
    ~Blas(){if(library&&dlclose(library))abort_api("dlclose owner retirement",-1);}
};
struct Context {
    const std::thread::id owner=std::this_thread::get_id();
    const int device;
    uint64_t generation=0,calls=0;
    bool poisoned=false;
    cudaStream_t stream=nullptr;
    cudaEvent_t input_ready=nullptr,output_ready=nullptr;
    void* workspace=nullptr;
    float* scratch=nullptr;
    cublasHandle_t handle=nullptr;
    std::unique_ptr<Blas> api;
    std::array<cudaStream_t,2> callers{};
    size_t caller_count=0;
    explicit Context(int rank,const char* provider):device(rank){
        try{
            int current=-1;cuda_check(cudaGetDevice(&current),GET_DEVICE);if(current!=device)reject(DEVICE);
            api=std::make_unique<Blas>(provider);
            cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),CREATE_STREAM);
            blas_check(api->create(&handle),CREATE_HANDLE);blas_check(api->stream(handle,stream),SET_STREAM);
            cuda_check(cudaMalloc(&workspace,WORKSPACE),ALLOCATE_WORKSPACE);blas_check(api->workspace(handle,workspace,WORKSPACE),SET_WORKSPACE);
            cuda_check(cudaMalloc(reinterpret_cast<void**>(&scratch),SCRATCH),ALLOCATE_SCRATCH);
            cuda_check(cudaEventCreateWithFlags(&input_ready,cudaEventDisableTiming),CREATE_INPUT);
            cuda_check(cudaEventCreateWithFlags(&output_ready,cudaEventDisableTiming),CREATE_OUTPUT);
        }catch(...){release();throw;}
    }
    void owner_check(){
        if(owner!=std::this_thread::get_id())reject(THREAD);
        int current=-1;cuda_check(cudaGetDevice(&current),GET_DEVICE);if(current!=device)reject(DEVICE);
    }
    void drain()noexcept{
        if(stream)release_check(cudaStreamSynchronize(stream),"cudaStreamSynchronize private");
        for(size_t i=0;i<caller_count;++i)release_check(cudaStreamSynchronize(callers[i]),"cudaStreamSynchronize borrowed caller");
    }
    void release()noexcept{
        if(owner!=std::this_thread::get_id())abort_api("foreign-thread Context retirement",-1);
        // Before stream creation no work could have been submitted by this Context.
        if(stream){int current=-1;release_check(cudaGetDevice(&current),"cudaGetDevice retirement");if(current!=device)abort_api("foreign-device Context retirement",current);}
        drain();
        if(handle){const auto rc=api->destroy(handle);if(rc!=CUBLAS_STATUS_SUCCESS)abort_api("cublasDestroy_v2",int(rc));handle=nullptr;}
        if(scratch){release_check(cudaFree(scratch),"cudaFree scratch");scratch=nullptr;}
        if(workspace){release_check(cudaFree(workspace),"cudaFree workspace");workspace=nullptr;}
        if(output_ready){release_check(cudaEventDestroy(output_ready),"cudaEventDestroy output");output_ready=nullptr;}
        if(input_ready){release_check(cudaEventDestroy(input_ready),"cudaEventDestroy input");input_ready=nullptr;}
        if(stream){release_check(cudaStreamDestroy(stream),"cudaStreamDestroy private");stream=nullptr;}
    }
    ~Context(){release();}
};
std::mutex registry_mutex;
std::unordered_map<void*,std::shared_ptr<Context>> registry;
std::atomic<uint64_t> next_generation{1};
std::shared_ptr<Context> lookup(RouterHandle handle){
    std::lock_guard<std::mutex> lock(registry_mutex);const auto i=registry.find(handle.address);
    if(!handle.address||!handle.generation||i==registry.end()||i->second->generation!=handle.generation)reject(HANDLE);
    return i->second;
}
bool overlap(const void* a,size_t an,const void* b,size_t bn){
    const auto x=reinterpret_cast<uintptr_t>(a),y=reinterpret_cast<uintptr_t>(b);
    if(!x||!y||an>std::numeric_limits<uintptr_t>::max()-x||bn>std::numeric_limits<uintptr_t>::max()-y)reject(ARGUMENT);
    return x<y+bn&&y<x+an;
}
int publish(RouterError* out,RouterError value){if(out)*out=value;return int(value.stage);}
}
extern "C" int router_context_create(int rank,const char* provider,RouterHandle* out,RouterError* error)noexcept{
    if(!out||!error)return publish(error,{ARGUMENT,0,0,0});
    *out={nullptr,0};*error={0,0,0,0};
    try{
        if(rank<0||rank>=8||!provider||provider[0]!='/')reject(ARGUMENT);
        const char* config=std::getenv("CUBLAS_WORKSPACE_CONFIG");if(!config||std::strcmp(config,":16:8"))reject(CONFIGURATION);
        uint64_t generation=next_generation.load();
        for(;;){
            if(!generation||generation==std::numeric_limits<uint64_t>::max())reject(COUNTER_OVERFLOW);
            if(next_generation.compare_exchange_weak(generation,generation+1))break;
        }
        auto context=std::make_shared<Context>(rank,provider);context->generation=generation;
        {std::lock_guard<std::mutex> lock(registry_mutex);if(!registry.emplace(context.get(),context).second)reject(HANDLE);}
        *out={context.get(),generation};return 0;
    }catch(const Failure& f){return publish(error,f.error);}catch(...){return publish(error,{ARGUMENT,0,0,0});}
}
extern "C" int router_context_route(RouterHandle token,void* caller_value,const float* x,const float* gate,const float* bias,float* weights,uint32_t* ids,uint32_t rows,RouterError* error)noexcept{
    if(!error)return ARGUMENT;
    *error={0,0,0,0};std::shared_ptr<Context> context;bool submitted=false;
    try{
        context=lookup(token);context->owner_check();if(context->poisoned)throw Failure{RouterError{POISONED,0,0,1}};
        if(!caller_value||!x||!gate||!bias||!weights||!ids||!(rows==1||rows==3||rows==32||rows==64))reject(ARGUMENT);
        const std::array<const void*,5> pointers{x,gate,bias,weights,ids};
        const std::array<size_t,5> sizes{size_t(rows)*6144*4,256*6144*4,256*4,size_t(rows)*8*4,size_t(rows)*8*4};
        for(size_t i=0;i<5;++i)for(size_t j=i+1;j<5;++j)if(overlap(pointers[i],sizes[i],pointers[j],sizes[j]))reject(OVERLAP);
        auto caller=reinterpret_cast<cudaStream_t>(caller_value);
        cudaStreamCaptureStatus status{};cuda_check(cudaStreamIsCapturing(caller,&status),QUERY_CALLER);if(status!=cudaStreamCaptureStatusNone)reject(CAPTURE);
        cuda_check(cudaStreamIsCapturing(context->stream,&status),QUERY_PRIVATE);if(status!=cudaStreamCaptureStatusNone)reject(CAPTURE);
        bool known=false;for(size_t i=0;i<context->caller_count;++i)known|=context->callers[i]==caller;
        if(!known){if(context->caller_count==context->callers.size())reject(CALLER_CAPACITY);context->callers[context->caller_count++]=caller;}
        if(context->calls==std::numeric_limits<uint64_t>::max())reject(COUNTER_OVERFLOW);
        submitted=true;
        cuda_check(cudaEventRecord(context->input_ready,caller),RECORD_INPUT);
        cuda_check(cudaStreamWaitEvent(context->stream,context->input_ready,0),WAIT_INPUT);
        const float alpha=1.0f,beta=0.0f;
        blas_check(context->api->gemm(context->handle,CUBLAS_OP_T,CUBLAS_OP_N,256,int(rows),6144,&alpha,gate,CUDA_R_32F,6144,x,CUDA_R_32F,6144,&beta,context->scratch,CUDA_R_32F,256,CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT),PROJECT);
        cuda_check(cudaError_t(prototype_router_select(context->stream,x,context->scratch,bias,weights,ids,int(rows))),SELECT);
        cuda_check(cudaEventRecord(context->output_ready,context->stream),RECORD_OUTPUT);
        cuda_check(cudaStreamWaitEvent(caller,context->output_ready,0),WAIT_OUTPUT);
        ++context->calls;return 0;
    }catch(const Failure& f){
        RouterError first=f.error;
        if(context&&submitted){context->poisoned=true;first.poisoned=1;context->drain();}
        return publish(error,first);
    }catch(...){
        if(context&&submitted){context->poisoned=true;context->drain();}
        return publish(error,{ARGUMENT,0,0,uint32_t(context&&context->poisoned)});
    }
}
extern "C" int router_context_resources(RouterHandle token,RouterResources* out,RouterError* error)noexcept{
    if(!out||!error)return publish(error,{ARGUMENT,0,0,0});
    *error={0,0,0,0};
    try{auto context=lookup(token);context->owner_check();*out={WORKSPACE,SCRATCH,context->calls,uint32_t(context->caller_count),uint32_t(context->poisoned)};return 0;}
    catch(const Failure& f){return publish(error,f.error);}catch(...){return publish(error,{ARGUMENT,0,0,0});}
}
extern "C" int router_context_destroy(RouterHandle token,RouterError* error)noexcept{
    if(!error)return ARGUMENT;
    *error={0,0,0,0};
    try{
        auto context=lookup(token);context->owner_check();
        {std::lock_guard<std::mutex> lock(registry_mutex);if(registry.erase(token.address)!=1)reject(HANDLE);}
        context.reset();return 0;
    }catch(const Failure& f){return publish(error,f.error);}catch(...){return publish(error,{ARGUMENT,0,0,0});}
}
extern "C" const char* router_context_error_name(uint32_t stage)noexcept{
    switch(stage){
        case OK:return "success";case ARGUMENT:return "argument";case HANDLE:return "handle_generation";case THREAD:return "owner_thread";case DEVICE:return "owner_device";case CAPTURE:return "capture_unsupported";case POISONED:return "poisoned";case CALLER_CAPACITY:return "caller_stream_capacity";case OVERLAP:return "pointer_overlap";case CONFIGURATION:return "creation_workspace_configuration";case LIBRARY:return "dlopen";case SYMBOL:return "dlsym";
        case GET_DEVICE:return "cudaGetDevice";case CREATE_STREAM:return "cudaStreamCreateWithFlags";case CREATE_HANDLE:return "cublasCreate_v2";case SET_STREAM:return "cublasSetStream_v2";case ALLOCATE_WORKSPACE:return "cudaMalloc_workspace";case SET_WORKSPACE:return "cublasSetWorkspace_v2";case ALLOCATE_SCRATCH:return "cudaMalloc_scratch";case CREATE_INPUT:return "cudaEventCreate_input";case CREATE_OUTPUT:return "cudaEventCreate_output";
        case QUERY_CALLER:return "cudaStreamIsCapturing_caller";case QUERY_PRIVATE:return "cudaStreamIsCapturing_private";case RECORD_INPUT:return "cudaEventRecord_input";case WAIT_INPUT:return "cudaStreamWaitEvent_private";case PROJECT:return "cublasGemmEx_FP32_PEDANTIC";case SELECT:return "prototype_router_select";case RECORD_OUTPUT:return "cudaEventRecord_output";case WAIT_OUTPUT:return "cudaStreamWaitEvent_caller";case COUNTER_OVERFLOW:return "counter_overflow";default:return "unknown_stage";
    }
}
