// Exact original ContextBase and Atlas definitions remain owned by the original DLL.
#include "banked_status.cpp"
#include <algorithm>
#include <array>
#include <cstring>

namespace mimo26f_completed {
thread_local std::string diagnostic;
struct Copy {
    const void* source;
    void* destination;
    uint64_t bytes;
    int32_t kind;
    uint32_t reserved;
};
static_assert(sizeof(Copy)==32,"Fixed public snapshot copy ABI");
void check(cudaError_t code,const char* api) {
    if(code!=cudaSuccess)throw std::runtime_error(std::string(api)+": "+std::to_string(int(code)));
}
void inspect(cudaGraph_t graph,const Copy* copies,size_t count) {
    if(!graph||!copies||count<7||count>10)throw std::invalid_argument("invalid complete snapshot source inventory");
    for(size_t i=0;i<count;++i) {
        const auto& c=copies[i];
        if(!c.source||!c.destination||(c.bytes!=4&&c.bytes!=16)||c.reserved||
           reinterpret_cast<uintptr_t>(c.source)%4||reinterpret_cast<uintptr_t>(c.destination)%4||
           (c.kind!=cudaMemcpyDeviceToHost&&c.kind!=cudaMemcpyHostToDevice))
            throw std::invalid_argument("invalid fixed snapshot copy binding");
    }
    size_t nodes_count=0;check(cudaGraphGetNodes(graph,nullptr,&nodes_count),"cudaGraphGetNodes(count)");
    std::fprintf(stderr,"LOCAL_SNAPSHOT_SOURCE_NODES actual=%zu expected=%zu copies=%zu\n",nodes_count,count+1,count);std::fflush(stderr);
    if(nodes_count!=count+1)throw std::invalid_argument("snapshot source lost its original phase kernel or copy inventory");
    std::vector<cudaGraphNode_t> nodes(nodes_count);size_t actual=nodes_count;
    check(cudaGraphGetNodes(graph,nodes.data(),&actual),"cudaGraphGetNodes(nodes)");
    if(actual!=nodes_count||std::any_of(nodes.begin(),nodes.end(),[](auto p){return !p;}))
        throw std::invalid_argument("snapshot source changed its complete node inventory");
    size_t edge_count=0;check(cudaGraphGetEdges(graph,nullptr,nullptr,nullptr,&edge_count),"cudaGraphGetEdges(count)");
    if(edge_count!=count)throw std::invalid_argument("snapshot source is not one complete chain");
    std::vector<cudaGraphNode_t> from(edge_count),to(edge_count);
    std::vector<cudaGraphEdgeData> data(edge_count);actual=edge_count;
    check(cudaGraphGetEdges(graph,from.data(),to.data(),data.data(),&actual),"cudaGraphGetEdges(edges)");
    if(actual!=edge_count)throw std::invalid_argument("snapshot edge inventory changed");
    std::vector<size_t> incoming(nodes_count,0),next(nodes_count,nodes_count);
    const cudaGraphEdgeData zero{};
    for(size_t i=0;i<edge_count;++i) {
        if(std::memcmp(&data[i],&zero,sizeof(zero)))throw std::invalid_argument("snapshot dependency data is not the original full dependency");
        const auto a=std::find(nodes.begin(),nodes.end(),from[i]);const auto b=std::find(nodes.begin(),nodes.end(),to[i]);
        if(a==nodes.end()||b==nodes.end()||a==b)throw std::invalid_argument("snapshot edge references a foreign or repeated node");
        const size_t ai=size_t(a-nodes.begin()),bi=size_t(b-nodes.begin());
        if(next[ai]!=nodes_count||incoming[bi]++)throw std::invalid_argument("snapshot source branched or repeated an edge");
        next[ai]=bi;
    }
    size_t root=nodes_count;
    for(size_t i=0;i<nodes_count;++i)if(incoming[i]==0) {
        if(root!=nodes_count)throw std::invalid_argument("snapshot source has multiple roots");root=i;
    }
    if(root==nodes_count)throw std::invalid_argument("snapshot source has no original phase entry");
    std::vector<bool> seen(nodes_count,false);size_t position=0;
    for(size_t at=root;at!=nodes_count;at=next[at],++position) {
        if(seen[at])throw std::invalid_argument("snapshot source contains a cycle");seen[at]=true;
        cudaGraphNodeType type;check(cudaGraphNodeGetType(nodes[at],&type),"cudaGraphNodeGetType");
        if(position==0) {
            if(type!=cudaGraphNodeTypeKernel)throw std::invalid_argument("snapshot must begin with the original consumed phase kernel");
        } else {
            if(type!=cudaGraphNodeTypeMemcpy)throw std::invalid_argument("snapshot tail contains an undeclared operation");
            cudaMemcpy3DParms p{};check(cudaGraphMemcpyNodeGetParams(nodes[at],&p),"cudaGraphMemcpyNodeGetParams");
            const auto& c=copies[position-1];
            std::fprintf(stderr,"LOCAL_SNAPSHOT_SOURCE_COPY index=%zu source=%p destination=%p width=%zu height=%zu depth=%zu kind=%d expected_source=%p expected_destination=%p expected_kind=%d\n",position-1,p.srcPtr.ptr,p.dstPtr.ptr,p.extent.width,p.extent.height,p.extent.depth,int(p.kind),c.source,c.destination,c.kind);std::fflush(stderr);
            if(p.srcArray||p.dstArray||p.srcPtr.ptr!=c.source||p.dstPtr.ptr!=c.destination||
               p.srcPos.x||p.srcPos.y||p.srcPos.z||p.dstPos.x||p.dstPos.y||p.dstPos.z||
               p.extent.width!=c.bytes||p.extent.height!=1||p.extent.depth!=1||int(p.kind)!=c.kind)
                throw std::invalid_argument("snapshot copy differs from its actual fixed original source or pinned destination");
        }
    }
    if(position!=nodes_count||std::any_of(seen.begin(),seen.end(),[](bool v){return !v;}))
        throw std::invalid_argument("snapshot source contains disconnected operations");
}
}
extern "C" int mimo26f_local_snapshot_inspect(void* graph,const mimo26f_completed::Copy* copies,size_t count) noexcept {
    try{mimo26f_completed::inspect(static_cast<cudaGraph_t>(graph),copies,count);mimo26f_completed::diagnostic.clear();return 0;}
    catch(const std::exception& e){mimo26f_completed::diagnostic=e.what();return 1;}
}
// This API consumes an actual Root completion witness, enforced by its private Rust caller.
// It performs no CUDA call and never substitutes an opaque layout or a new mathematical status.
extern "C" int mimo26f_local_context_finish_observed(void* opaque,const void* actual_error,int32_t code,int32_t device) noexcept {
    try {
        auto* c=mimo26f_r4_device_meta::get(opaque);
        if(c->owner!=std::this_thread::get_id())throw std::invalid_argument("device metadata foreign thread");
        if(c->device!=device)throw std::invalid_argument("device metadata wrong device");
        if(!c->bound||c->poisoned||!c->atlas||!c->error||actual_error!=c->error)
            throw std::invalid_argument("observed completion lost the actual bound Context error owner");
        c->busy=false;
        if(code){c->poisoned=true;throw std::invalid_argument("device metadata status "+std::to_string(code));}
        mimo26f_completed::diagnostic.clear();return 0;
    }catch(const std::exception& e){mimo26f_completed::diagnostic=e.what();return 1;}
}
extern "C" const char* mimo26f_local_snapshot_error() noexcept{return mimo26f_completed::diagnostic.c_str();}
