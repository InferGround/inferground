// SPDX-License-Identifier: Apache-2.0
// Qualification only: no model weights, inference timing or service claims.
#include <cuda_runtime_api.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <set>

extern "C" int mimo26f_capacity_kv_preload();
extern "C" int mimo26f_capacity_kv_store(void *,const uint16_t *,size_t,const uint16_t *,size_t,
    const int64_t *,size_t,uint32_t,uint16_t *,uint32_t,size_t,uint32_t *);

namespace {
constexpr uint32_t width=576;
[[noreturn]] void fail(const char *what, int status=1) {
    std::fprintf(stderr,"PACKED_KV_QUALIFICATION_FAIL %s status=%d\n",what,status);
    std::fflush(stderr);
    // Unknown stream completion must not unwind and destroy live allocations.
    std::_Exit(3);
}
void cuda(cudaError_t status,const char *what) { if(status!=cudaSuccess)fail(what,status); }
void ok(int status,const char *what) { if(status)fail(what,status); }
void expect(bool good,const char *what) { if(!good)fail(what); }
struct Device {
    void *p=nullptr;
    explicit Device(size_t bytes) {cuda(cudaMalloc(&p,bytes),"allocate");}
    ~Device() {cuda(cudaFree(p),"free after final drain");}
    template<class T>T *as() {return static_cast<T *>(p);}
};
struct Args {
    void *stream=reinterpret_cast<void *>(0x1000);
    const uint16_t *latent=reinterpret_cast<const uint16_t *>(0x100000);
    size_t latent_n=512;
    const uint16_t *rope=reinterpret_cast<const uint16_t *>(0x200000);
    size_t rope_n=64;
    const int64_t *loc=reinterpret_cast<const int64_t *>(0x300000);
    size_t loc_n=1;
    uint32_t rows=1;
    uint16_t *cache=reinterpret_cast<uint16_t *>(0x400000);
    uint32_t tokens=128;
    size_t cache_n=128*576;
    uint32_t *flags=reinterpret_cast<uint32_t *>(0x500000);
    int run()const{return mimo26f_capacity_kv_store(stream,latent,latent_n,rope,rope_n,
        loc,loc_n,rows,cache,tokens,cache_n,flags);}
};
unsigned cpu_gates() {
    unsigned count=0;
    auto rejected=[&](Args bad){expect(bad.run()<0,"invalid host ABI was accepted");++count;};
    Args a;a.stream=nullptr;rejected(a);
    a=Args{};a.rows=1025;rejected(a);
    a=Args{};a.tokens=0;rejected(a);
    a=Args{};a.tokens=static_cast<uint32_t>(INT32_MAX)+1;rejected(a);
    a=Args{};--a.latent_n;rejected(a);
    a=Args{};--a.rope_n;rejected(a);
    a=Args{};a.loc_n=0;rejected(a);
    a=Args{};--a.cache_n;rejected(a);
    a=Args{};a.latent=nullptr;rejected(a);
    a=Args{};a.rope=nullptr;rejected(a);
    a=Args{};a.loc=nullptr;rejected(a);
    a=Args{};a.cache=nullptr;rejected(a);
    a=Args{};a.flags=nullptr;rejected(a);
    a=Args{};a.latent=reinterpret_cast<const uint16_t *>(0x100002);rejected(a);
    a=Args{};a.latent_n=SIZE_MAX;rejected(a);
    a=Args{};a.cache=const_cast<uint16_t *>(a.latent);rejected(a);
    a=Args{};a.flags=reinterpret_cast<uint32_t *>(a.cache);rejected(a);
    a=Args{};a.loc=reinterpret_cast<const int64_t *>(a.rope);rejected(a);
    a=Args{};a.rows=0;expect(a.run()==0,"idle must not launch");++count;
    return count;
}

struct Case {
    cudaStream_t stream;
    uint32_t rows,tokens;
    Device latent,rope,locations,cache,flags;
    std::vector<uint16_t> host_latent,host_rope,reference,actual;
    std::vector<int64_t> loc;
    Case(cudaStream_t s,uint32_t r,uint32_t t):stream(s),rows(r),tokens(t),
      latent(static_cast<size_t>(r)*512*2),rope(static_cast<size_t>(r)*64*2),
      locations(static_cast<size_t>(r)*8),cache(static_cast<size_t>(t)*576*2),flags(4),
      host_latent(static_cast<size_t>(r)*512),host_rope(static_cast<size_t>(r)*64),
      reference(static_cast<size_t>(t)*576,0xa5a5),actual(reference.size()),loc(r) {
        for(size_t i=0;i<host_latent.size();++i)host_latent[i]=static_cast<uint16_t>(i*29+0x7f80);
        for(size_t i=0;i<host_rope.size();++i)host_rope[i]=static_cast<uint16_t>(i*13+0x8001);
        for(uint32_t i=0;i<r;++i)loc[i]=static_cast<int64_t>((i*37+7)%t);
        if(t==1048576) {
            for(uint32_t i=0;i<r;++i)loc[i]=t-1-i*131;
            loc[1]=0;loc[2]=127;loc[3]=128;
        }
        expect(std::set<int64_t>(loc.begin(),loc.end()).size()==loc.size(),"qualification locations must be unique");
        upload();reset();
    }
    void upload() {
        cuda(cudaMemcpyAsync(latent.p,host_latent.data(),host_latent.size()*2,cudaMemcpyHostToDevice,stream),"upload latent");
        cuda(cudaMemcpyAsync(rope.p,host_rope.data(),host_rope.size()*2,cudaMemcpyHostToDevice,stream),"upload rope");
        cuda(cudaMemcpyAsync(locations.p,loc.data(),loc.size()*8,cudaMemcpyHostToDevice,stream),"upload locations");
    }
    void reset() {
        cuda(cudaMemsetAsync(cache.p,0xa5,reference.size()*2,stream),"initialize cache");
        cuda(cudaMemsetAsync(flags.p,0,4,stream),"initialize sticky status");
        std::fill(reference.begin(),reference.end(),0xa5a5);
    }
    void launch() {ok(mimo26f_capacity_kv_store(stream,latent.as<uint16_t>(),host_latent.size(),
        rope.as<uint16_t>(),host_rope.size(),locations.as<int64_t>(),loc.size(),rows,
        cache.as<uint16_t>(),tokens,reference.size(),flags.as<uint32_t>()),"launch packed store");}
    void apply_reference() {
        for(uint32_t i=0;i<rows;++i) {
            const auto offset=static_cast<size_t>(loc[i])*width;
            std::copy_n(host_latent.data()+static_cast<size_t>(i)*512,512,reference.data()+offset);
            std::copy_n(host_rope.data()+static_cast<size_t>(i)*64,64,reference.data()+offset+512);
        }
    }
    void judge(uint32_t status) {
        cuda(cudaStreamSynchronize(stream),"final owner stream fence");
        uint32_t got=0;cuda(cudaMemcpy(&got,flags.p,4,cudaMemcpyDeviceToHost),"read status");
        expect(got==status,"sticky status mismatch");
        cuda(cudaMemcpy(actual.data(),cache.p,actual.size()*2,cudaMemcpyDeviceToHost),"read complete cache matrix");
        expect(actual==reference,"complete cache matrix is not bitwise equal");
    }
};
}
int main(int argc,char **argv) {
    const auto gates=cpu_gates();
    if(argc==2 && std::string(argv[1])=="--cpu-only") {
        std::printf("{\"verdict\":\"PASS_HOST_ABI\",\"gates\":%u,\"gpu_used\":false}\n",gates);return 0;
    }
    expect(argc==2,"rank argument required");const int rank=std::atoi(argv[1]);
    expect(rank>=0 && rank<8,"rank outside DP8");cuda(cudaSetDevice(rank),"bind rank");
    cudaStream_t stream=nullptr;cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create owner stream");
    ok(mimo26f_capacity_kv_preload(),"cold prepare store functions");
    unsigned matrices=0;
    for(uint32_t rows: {1u,2u,16u,64u,1024u}) {
        Case c(stream,rows,4096);c.launch();c.apply_reference();c.judge(0);++matrices;
    }
    {Case c(stream,16,1048576);c.launch();c.apply_reference();c.judge(0);++matrices;}
    {
        Case c(stream,16,4096);c.loc[7]=4096;c.upload();c.launch();c.judge(1);++matrices;
        c.loc[7]=3000;c.upload();c.launch();c.judge(1);++matrices;
        c.reset();c.launch();c.apply_reference();c.judge(0);++matrices;
        c.reset();c.loc[7]=c.loc[2];c.upload();c.launch();c.judge(2);++matrices;
        c.reset();c.loc[7]=-1;c.upload();c.launch();c.judge(1);++matrices;
    }
    {
        Case c(stream,16,4096);cuda(cudaStreamSynchronize(stream),"drain before capture");
        cudaGraph_t graph=nullptr;cudaGraphExec_t executable=nullptr;
        cuda(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"begin capture");
        c.launch();cuda(cudaStreamEndCapture(stream,&graph),"end capture");
        cuda(cudaGraphInstantiate(&executable,graph,0),"instantiate capture");
        cuda(cudaGraphLaunch(executable,stream),"first replay");c.apply_reference();c.judge(0);++matrices;
        for(auto &location:c.loc)location+=1024;
        for(auto &value:c.host_latent)value^=0x55aa;
        for(auto &value:c.host_rope)value^=0x33cc;
        c.upload();cuda(cudaGraphLaunch(executable,stream),"replay changed live locations");
        c.apply_reference();c.judge(0);++matrices;
        cuda(cudaGraphExecDestroy(executable),"destroy drained executable");cuda(cudaGraphDestroy(graph),"destroy graph");
    }
    cuda(cudaStreamSynchronize(stream),"final complete stream");cuda(cudaStreamDestroy(stream),"destroy drained stream");
    std::printf("{\"verdict\":\"PASS_PACKED_KV_LEAF\",\"rank\":%d,\"host_abi_gates\":%u,\"complete_matrix_comparisons\":%u,\"physical_cache_boundary_tokens\":1048576,\"model_forward_qualified\":false}\n",rank,gates,matrices);
    return 0;
}
