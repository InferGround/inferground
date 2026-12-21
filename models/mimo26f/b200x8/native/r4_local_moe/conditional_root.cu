// Conditional assembly ports the CUDA 13 IF example and actual qualified 3055 wiring.
// Rust owns every borrowed source, allocation, module, bank and actual Rc stream.
#include "conditional_root.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

static thread_local std::string local_error;
static void fatal(const char* text) {
    std::fprintf(stderr,"local-moe-root: %s; abort with all actual owners live\n",text);
    std::fflush(stderr);std::abort();
}
static void check(cudaError_t code,const char* api) {
    if(code!=cudaSuccess) {
        std::fprintf(stderr,"local-moe-root FIRST_API_ERROR %s: %d %s\n",api,int(code),cudaGetErrorString(code));
        std::fflush(stderr);
        throw std::runtime_error(std::string(api)+": "+std::to_string(int(code))+" "+cudaGetErrorString(code));
    }
}
#define CK(call) check((call),#call)
__global__ void local_set_condition(cudaGraphConditionalHandle handle,uint32_t* status) {
    if(threadIdx.x==0&&blockIdx.x==0)cudaGraphSetConditional(handle,atomicAdd(status,0u)==0u);
}
struct Errors {const uint32_t* values[4];uint32_t count,base;};
__global__ void local_propagate_errors(uint32_t* status,Errors sources) {
    if(threadIdx.x==0&&blockIdx.x==0)for(uint32_t i=0;i<sources.count;i++)
        if(*sources.values[i])atomicCAS(status,0u,sources.base+i);
}

static void pointer_span(const void* value,size_t bytes,int device) {
    if(!value||reinterpret_cast<uintptr_t>(value)%4||!bytes||bytes>UINTPTR_MAX-reinterpret_cast<uintptr_t>(value))
        throw std::invalid_argument("invalid actual status span");
    cudaPointerAttributes attributes{};CK(cudaPointerGetAttributes(&attributes,value));
    if(attributes.type!=cudaMemoryTypeDevice||attributes.device!=device)
        throw std::invalid_argument("status has a foreign actual allocation owner");
    CUdeviceptr base=0;size_t capacity=0;
    if(cuMemGetAddressRange(&base,&capacity,reinterpret_cast<CUdeviceptr>(value))!=CUDA_SUCCESS)
        throw std::invalid_argument("status has no original cudaMalloc allocation");
    uintptr_t start=reinterpret_cast<uintptr_t>(value);
    if(start<base||bytes>capacity||start-base>capacity-bytes)
        throw std::invalid_argument("status extent exceeds actual original allocation");
}
struct LocalRoot {
    Mimo26fLocalRootConfig config;
    std::thread::id thread;
    cudaStream_t stream;
    CUcontext context;
    cudaGraph_t root=nullptr;
    cudaGraphExec_t executable=nullptr;
    cudaGraphNode_t previous=nullptr,selected=nullptr;
    bool poisoned=false,owner_admitted=false;
    uint64_t cold=0,hot=0,launches=0;
    explicit LocalRoot(const Mimo26fLocalRootConfig& value):config(value),thread(std::this_thread::get_id()),
        stream(static_cast<cudaStream_t>(value.stream)),context(static_cast<CUcontext>(value.context)){}
    void actual_owner() const {
        if(thread!=std::this_thread::get_id())throw std::invalid_argument("foreign actual root thread");
        int current=-1;CK(cudaGetDevice(&current));CUcontext now=nullptr;
        if(current!=config.rank||cuCtxGetCurrent(&now)!=CUDA_SUCCESS||now!=context||!context)
            throw std::invalid_argument("foreign actual root device or context");
    }
    void admit() const {
        actual_owner();
        if(poisoned)throw std::invalid_argument("local MoE root is permanently poisoned");
        cudaStreamCaptureStatus capture{};CK(cudaStreamIsCapturing(stream,&capture));
        if(capture!=cudaStreamCaptureStatusNone)throw std::invalid_argument("root operation during capture");
    }
    void drain() const {
        try{actual_owner();}catch(...){fatal("final completion reached foreign actual owner");}
        if(cudaStreamSynchronize(stream)!=cudaSuccess)fatal("actual root completion is unknown");
    }
    ~LocalRoot() {
        if(!owner_admitted){if(root||executable)fatal("unadmitted owner has native graphs");return;}
        drain();
        if(executable&&cudaGraphExecDestroy(executable)!=cudaSuccess)fatal("root executable retirement failed");
        if(root&&cudaGraphDestroy(root)!=cudaSuccess)fatal("root graph retirement failed");
        // All borrowed sources/resources and the actual stream remain Rust-owned.
    }
    void child(cudaGraph_t graph,cudaGraphNode_t* node=nullptr,cudaGraph_t parent=nullptr,
        cudaGraphNode_t dependency=nullptr) {
        cudaGraphNode_t made=nullptr;
        const bool body=parent!=nullptr;
        auto last=body?dependency:previous;auto target=body?parent:root;
        auto code=cudaGraphAddChildGraphNode(&made,target,last?&last:nullptr,last?1:0,graph);
        if(code!=cudaSuccess&&made)fatal("failed child creation returned an unknown node");
        check(code,"cudaGraphAddChildGraphNode");
        if(!made)throw std::runtime_error("child creation returned a null node");
        if(node)*node=made;
        if(!body)previous=made;
    }
    void propagate(Errors errors) {
        cudaKernelNodeParams params{};params.func=reinterpret_cast<void*>(local_propagate_errors);
        params.gridDim=dim3(1);params.blockDim=dim3(1);
        void* arguments[]={&config.phase_status,&errors};params.kernelParams=arguments;
        cudaGraphNode_t made=nullptr;
        auto code=cudaGraphAddKernelNode(&made,root,previous?&previous:nullptr,previous?1:0,&params);
        if(code!=cudaSuccess&&made)fatal("failed error node creation returned an unknown node");
        check(code,"cudaGraphAddKernelNode error propagation");
        if(!made)throw std::runtime_error("error propagation returned a null node");previous=made;
    }
    void condition(cudaGraph_t graph,bool expert=false) {
        cudaGraphConditionalHandle handle=0;
        auto code=cudaGraphConditionalHandleCreate(&handle,root,0,cudaGraphCondAssignDefault);
        if(code!=cudaSuccess&&handle)fatal("failed conditional creation returned an unknown handle");
        check(code,"cudaGraphConditionalHandleCreate");
        cudaKernelNodeParams setter{};setter.func=reinterpret_cast<void*>(local_set_condition);
        setter.gridDim=dim3(1);setter.blockDim=dim3(1);
        void* arguments[]={&handle,&config.phase_status};setter.kernelParams=arguments;
        cudaGraphNode_t gate=nullptr;
        code=cudaGraphAddKernelNode(&gate,root,previous?&previous:nullptr,previous?1:0,&setter);
        if(code!=cudaSuccess&&gate)fatal("failed setter creation returned an unknown node");
        check(code,"cudaGraphAddKernelNode conditional setter");
        if(!gate)throw std::runtime_error("conditional setter returned a null node");
        cudaGraphNodeParams params{};params.type=cudaGraphNodeTypeConditional;
        params.conditional.handle=handle;params.conditional.type=cudaGraphCondTypeIf;params.conditional.size=1;
        cudaGraphNode_t branch=nullptr;
        code=cudaGraphAddNode(&branch,root,&gate,nullptr,1,&params);
        if(code!=cudaSuccess&&branch)fatal("failed IF creation returned an unknown node");
        check(code,"cudaGraphAddNode conditional IF");
        if(!branch||!params.conditional.phGraph_out||!params.conditional.phGraph_out[0])
            throw std::runtime_error("conditional IF has no actual body");
        cudaGraph_t body=params.conditional.phGraph_out[0];
        if(expert) {
            cudaGraphNode_t pre=nullptr;
            child(static_cast<cudaGraph_t>(config.expert_pre),&pre,body);
            child(static_cast<cudaGraph_t>(config.cores[0]),&selected,body,pre);
            child(static_cast<cudaGraph_t>(config.expert_post),nullptr,body,selected);
        }else{child(graph,nullptr,body);}
        previous=branch;
    }
    void update(size_t index,bool initial) {
        admit();
        if(index>=75)throw std::invalid_argument("root child layer outside original complete bank");
        auto code=cudaGraphExecChildGraphNodeSetParams(executable,selected,static_cast<cudaGraph_t>(config.cores[index]));
        if(code!=cudaSuccess){poisoned=true;check(code,"cudaGraphExecChildGraphNodeSetParams");}
        if(initial)cold++;else hot++;
    }
    void setup() {
        if(config.abi!=1||config.rank<0||config.rank>=8||!stream||!context)
            throw std::invalid_argument("invalid cold root configuration");
        admit();int device=-1;unsigned flags=0;
        CK(cudaStreamGetDevice(stream,&device));CK(cudaStreamGetFlags(stream,&flags));
        if(device!=config.rank||!(flags&cudaStreamNonBlocking))throw std::invalid_argument("root stream is not its actual nonblocking owner");
        owner_admitted=true;
        std::array<std::pair<const void*,size_t>,7> statuses={{{config.phase_status,4},{config.record_status,4},
            {config.route_status,4},{config.gate_status,16},{config.down_status,16},{config.return_status,config.rank==0?4u:0u},{config.finite_flag,4}}};
        for(size_t i=0;i<statuses.size();i++) {
            auto [pointer,bytes]=statuses[i];
            if(i==5&&config.rank!=0){if(pointer)throw std::invalid_argument("inactive return status must be absent");continue;}
            pointer_span(pointer,bytes,config.rank);
            auto first=reinterpret_cast<uintptr_t>(pointer);
            for(size_t j=0;j<i;j++)if(statuses[j].second) {
                auto other=reinterpret_cast<uintptr_t>(statuses[j].first);
                if(first<other+statuses[j].second&&other<first+bytes)throw std::invalid_argument("root actual status spans alias");
            }
        }
        for(auto value:config.boundary)if(!value)throw std::invalid_argument("missing actual phase source");
        for(auto value:config.cores)if(!value)throw std::invalid_argument("missing actual expert source");
        if(!config.dispatch||!config.expert_pre||!config.expert_post||!config.returned||!config.finish)
            throw std::invalid_argument("missing actual complete work source");
        auto code=cudaGraphCreate(&root,0);
        if(code!=cudaSuccess&&root)fatal("failed root creation returned an unknown graph");
        check(code,"cudaGraphCreate");if(!root)throw std::runtime_error("root creation returned null");
        child(static_cast<cudaGraph_t>(config.boundary[0]));condition(static_cast<cudaGraph_t>(config.dispatch));
        child(static_cast<cudaGraph_t>(config.boundary[1]));condition(nullptr,true);
        propagate(Errors{{config.record_status,config.route_status,config.gate_status,config.down_status},4,4001});
        child(static_cast<cudaGraph_t>(config.boundary[2]));condition(static_cast<cudaGraph_t>(config.returned));
        if(config.rank==0)propagate(Errors{{config.return_status,nullptr,nullptr,nullptr},1,4101});
        child(static_cast<cudaGraph_t>(config.boundary[3]));condition(static_cast<cudaGraph_t>(config.finish));
        propagate(Errors{{config.finite_flag,nullptr,nullptr,nullptr},1,4201});
        child(static_cast<cudaGraph_t>(config.boundary[4]));child(static_cast<cudaGraph_t>(config.boundary[5]));
        size_t nodes=0,edges=0;CK(cudaGraphGetNodes(root,nullptr,&nodes));CK(cudaGraphGetEdges(root,nullptr,nullptr,nullptr,&edges));
        if(nodes!=size_t(config.rank==0?17:16)||edges!=nodes-1)
            throw std::runtime_error("actual conditional root lost its linear bounded protocol");
        code=cudaGraphInstantiateWithFlags(&executable,root,0);
        if(code!=cudaSuccess&&executable)fatal("failed root instantiate returned an unknown executable");
        check(code,"cudaGraphInstantiateWithFlags");if(!executable)throw std::runtime_error("instantiate returned null");
        for(size_t i=0;i<75;i++)update(i,true);update(0,true);
        CK(cudaGraphUpload(executable,stream));drain();
    }
};
static LocalRoot* actual(void* raw) {
    if(!raw)throw std::invalid_argument("missing actual root owner");return static_cast<LocalRoot*>(raw);
}
extern "C" int mimo26f_local_root_load() noexcept {
    try{cudaFuncAttributes a{};CK(cudaFuncGetAttributes(&a,local_set_condition));CK(cudaFuncGetAttributes(&a,local_propagate_errors));local_error.clear();return 0;}
    catch(const std::exception& e){local_error=e.what();return 1;}
}
extern "C" int mimo26f_local_root_create(const Mimo26fLocalRootConfig* config,void** out) noexcept {
    try {
        if(!out)throw std::invalid_argument("missing actual root output");*out=nullptr;
        if(!config)throw std::invalid_argument("missing actual root configuration");
        // Pure geometry rejection precedes constructing an owner whose destructor drains.
        if(mimo26f_local_root_geometry(config)!=0)
            throw std::invalid_argument("invalid root configuration ABI or actual owner");
        auto state=std::make_unique<LocalRoot>(*config);state->setup();*out=state.release();local_error.clear();return 0;
    }catch(const std::exception& e){local_error=e.what();return 1;}
}
extern "C" int mimo26f_local_root_launch(void* raw,uint32_t layer) noexcept {
    bool accepted=false;
    try {
        auto* state=actual(raw);state->admit();
        if(layer<3||layer>=78)throw std::invalid_argument("root layer outside original sparse bank");
        accepted=true;state->update(layer-3,false);
        auto code=cudaGraphLaunch(state->executable,state->stream);
        if(code!=cudaSuccess){state->poisoned=true;check(code,"cudaGraphLaunch");}
        state->launches++;local_error.clear();return 0;
    }catch(const std::exception& e){if(accepted)static_cast<LocalRoot*>(raw)->poisoned=true;local_error=e.what();return 1;}
}
extern "C" int mimo26f_local_root_drain(void* raw) noexcept {
    try{actual(raw)->drain();local_error.clear();return 0;}catch(const std::exception& e){local_error=e.what();return 1;}
}
extern "C" int mimo26f_local_root_poison(void* raw) noexcept {
    try{auto* state=actual(raw);state->actual_owner();state->poisoned=true;local_error.clear();return 0;}
    catch(const std::exception& e){local_error=e.what();return 1;}
}
extern "C" int mimo26f_local_root_identity(void* raw,uint64_t* out,size_t count) noexcept {
    try {
        if(!out||count!=9)throw std::invalid_argument("invalid root identity output extent");
        auto* state=actual(raw);state->admit();
        uint64_t values[9]={uint64_t(state->config.rank),reinterpret_cast<uintptr_t>(state->context),
            reinterpret_cast<uintptr_t>(state->stream),reinterpret_cast<uintptr_t>(state->root),
            reinterpret_cast<uintptr_t>(state->executable),reinterpret_cast<uintptr_t>(state->selected),state->cold,state->hot,state->launches};
        std::memcpy(out,values,sizeof(values));local_error.clear();return 0;
    }catch(const std::exception& e){local_error=e.what();return 1;}
}
extern "C" int mimo26f_local_root_destroy(void* raw) noexcept {
    try{auto* state=actual(raw);state->actual_owner();delete state;local_error.clear();return 0;}
    catch(const std::exception& e){local_error=e.what();return 1;}
}
extern "C" const char* mimo26f_local_root_error() noexcept{return local_error.c_str();}
