// Leaf qualification only: no weights, full model, or inference timing claim.
#include "packed_dsa.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
extern "C" int mimo26f_reference_dsa_k(const Mimo26fDsaK*);
extern "C" int mimo26f_reference_dsa_q(const Mimo26fDsaQ*);

static void cuda_check(cudaError_t status,const char* operation) {
    if(status!=cudaSuccess){std::fprintf(stderr,"DSA_QK_CUDA_FAIL %s %s\n",operation,cudaGetErrorString(status));std::abort();}
}
static void abi_check(int status,const char* operation) {
    if(status){std::fprintf(stderr,"DSA_QK_ABI_FAIL %s %d\n",operation,status);std::abort();}
}
static Mimo26fDsaBuffer allocation(size_t bytes) {
    void* pointer=nullptr;cuda_check(cudaMalloc(&pointer,bytes),"cudaMalloc");return {pointer,bytes};
}
static void upload(cudaStream_t stream,Mimo26fDsaBuffer target,const void* source,size_t bytes) {
    if(bytes>target.bytes)std::abort();
    cuda_check(cudaMemcpyAsync(target.data,source,bytes,cudaMemcpyHostToDevice,stream),"upload");
}
static std::vector<uint8_t> download(Mimo26fDsaBuffer source) {
    std::vector<uint8_t> result(source.bytes);cuda_check(cudaMemcpy(result.data(),source.data,source.bytes,cudaMemcpyDeviceToHost),"download");return result;
}
static void same(const std::vector<uint8_t>& actual,const std::vector<uint8_t>& expected,const char* label) {
    if(actual!=expected){size_t i=0;while(i<actual.size()&&i<expected.size()&&actual[i]==expected[i])++i;
        std::fprintf(stderr,"DSA_QK_MATRIX_FAIL %s at=%zu\n",label,i);std::abort();}
}
static size_t key_offset(uint32_t token){return size_t(token/64)*8448+size_t(token%64)*128;}
static size_t scale_offset(uint32_t token){return size_t(token/64)*8448+8192+size_t(token%64)*4;}
static void release(Mimo26fDsaBuffer buffer){cuda_check(cudaFree(buffer.data),"cudaFree");}

static void validate_metadata(const std::vector<int64_t>& positions,const std::vector<int64_t>& locations,uint32_t capacity) {
    if(positions.size()!=locations.size())std::abort();
    for(auto position:positions)if(position<0||position>=1048576)std::abort();
    for(auto location:locations)if(location<0||uint64_t(location)>=capacity)std::abort();
    auto sorted=locations;std::sort(sorted.begin(),sorted.end());
    if(std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end())std::abort();
}

static unsigned comparisons=0;
static unsigned cases=0;
static void run_case(cudaStream_t stream,Mimo26fDsaBuffer rope,uint32_t rows,uint32_t cache_tokens,bool graph_case) {
    const std::array<int64_t,15> landmarks={0,1,63,64,127,128,2047,2048,2049,32767,65535,131071,262143,524287,1048575};
    std::vector<int64_t> positions(rows),locations(rows),contiguous(rows);
    for(uint32_t i=0;i<rows;++i){positions[i]=landmarks[i%landmarks.size()];locations[i]=cache_tokens==1048576?1048575:(997*i+63)%cache_tokens;contiguous[i]=i;}
    if(cache_tokens==1048576)positions[0]=1048575;
    validate_metadata(positions,locations,cache_tokens);
    auto projected=allocation(rows*160*2);auto query=allocation(rows*32*128*2);
    auto loc=allocation(rows*8);auto pos=allocation(rows*8);auto ref_loc=allocation(rows*8);
    auto gamma=allocation(128*4);auto beta=allocation(128*4);auto cache=allocation(size_t(cache_tokens)*132);
    auto ref_cache=allocation(size_t((rows+63)/64)*64*132);
    auto q_fp8=allocation(rows*32*128);auto ref_q_fp8=allocation(rows*32*128);
    auto weights=allocation(rows*32*4);auto ref_weights=allocation(rows*32*4);
    std::vector<uint16_t> p(rows*160),q(rows*32*128);
    for(size_t i=0;i<p.size();++i)p[i]=uint16_t(0x3e80+(i*17)%384+((i%5==0)?0x8000:0));
    for(size_t i=0;i<q.size();++i)q[i]=uint16_t(0x3f00+(i*13)%256+((i%3==0)?0x8000:0));
    std::array<float,128> g{},b{};for(unsigned i=0;i<128;++i){g[i]=1.0f+float(i%7)/64;b[i]=float(int(i%9)-4)/128;}
    upload(stream,projected,p.data(),projected.bytes);upload(stream,query,q.data(),query.bytes);
    upload(stream,loc,locations.data(),loc.bytes);upload(stream,pos,positions.data(),pos.bytes);upload(stream,ref_loc,contiguous.data(),ref_loc.bytes);
    upload(stream,gamma,g.data(),gamma.bytes);upload(stream,beta,b.data(),beta.bytes);
    Mimo26fDsaK k{stream,rows,1048576,cache_tokens,0,projected,cache,loc,pos,gamma,beta,rope};
    Mimo26fDsaK kr=k;kr.cache=ref_cache;kr.locations=ref_loc;kr.cache_tokens=(rows+63)/64*64;
    Mimo26fDsaQ v{stream,rows,1048576,query,{static_cast<uint8_t*>(projected.data)+128*2,projected.bytes-128*2},pos,rope,q_fp8,weights};
    Mimo26fDsaQ vr=v;vr.query_fp8=ref_q_fp8;vr.weights_f32=ref_weights;
    cudaGraph_t graph=nullptr;cudaGraphExec_t executable=nullptr;cudaEvent_t completion=nullptr;
    const unsigned replays=graph_case?2:1;
    if(graph_case){
        // Preload and all host uploads complete before capture begins.
        cuda_check(cudaStreamSynchronize(stream),"pre-capture drain");
        cuda_check(cudaEventCreateWithFlags(&completion,cudaEventDisableTiming),"create outside fence");
        cuda_check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"begin capture");
        abi_check(mimo26f_capacity_dsa_k(&k),"captured K");abi_check(mimo26f_capacity_dsa_q(&v),"captured Q");
        cuda_check(cudaStreamEndCapture(stream,&graph),"end capture");
        cuda_check(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0),"instantiate");
    }
    for(unsigned replay=0;replay<replays;++replay){
        if(replay){
            for(uint32_t i=0;i<rows;++i){positions[i]=landmarks[(i+7)%landmarks.size()];locations[i]=(997*i+127)%cache_tokens;}
            validate_metadata(positions,locations,cache_tokens);
            upload(stream,loc,locations.data(),loc.bytes);upload(stream,pos,positions.data(),pos.bytes);
        }
        cuda_check(cudaMemsetAsync(cache.data,0xa5,cache.bytes,stream),"clear cache");
        cuda_check(cudaMemsetAsync(ref_cache.data,0xa5,ref_cache.bytes,stream),"clear reference cache");
        if(graph_case){
            cuda_check(cudaGraphLaunch(executable,stream),"graph replay");
            cuda_check(cudaEventRecord(completion,stream),"record outside fence");
            cuda_check(cudaEventSynchronize(completion),"wait outside fence");
        }else{abi_check(mimo26f_capacity_dsa_k(&k),"K");abi_check(mimo26f_capacity_dsa_q(&v),"Q");}
        abi_check(mimo26f_reference_dsa_k(&kr),"reference K");abi_check(mimo26f_reference_dsa_q(&vr),"reference Q");
        cuda_check(cudaStreamSynchronize(stream),"matrix completion");
        auto reference=download(ref_cache);std::vector<uint8_t> expected(cache.bytes,0xa5);
        for(uint32_t i=0;i<rows;++i){std::memcpy(expected.data()+key_offset(uint32_t(locations[i])),reference.data()+key_offset(i),128);
            std::memcpy(expected.data()+scale_offset(uint32_t(locations[i])),reference.data()+scale_offset(i),4);}
        same(download(cache),expected,"entire K cache including untouched bytes");
        same(download(q_fp8),download(ref_q_fp8),"all Q FP8 bytes");same(download(weights),download(ref_weights),"all FP32 gate bytes");
        comparisons+=3;
    }
    if(graph_case){cuda_check(cudaGraphExecDestroy(executable),"destroy executable");cuda_check(cudaGraphDestroy(graph),"destroy graph");cuda_check(cudaEventDestroy(completion),"destroy fence");}
    for(auto buffer:{projected,query,loc,pos,ref_loc,gamma,beta,cache,ref_cache,q_fp8,ref_q_fp8,weights,ref_weights})release(buffer);
    ++cases;
}
int main(int argc,char** argv){
    if(argc!=2) return 2;const int rank=std::atoi(argv[1]);if(rank<0||rank>=8)return 2;
    cuda_check(cudaSetDevice(rank),"set rank");cudaStream_t stream=nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream");
    abi_check(mimo26f_capacity_dsa_k_preload(rank),"preload K");abi_check(mimo26f_capacity_dsa_q_preload(rank),"preload Q");
    auto rope=allocation(size_t(1048576)*64*4);cuda_check(cudaMemsetAsync(rope.data,0,rope.bytes,stream),"clear rope storage");
    const std::array<int64_t,15> landmarks={0,1,63,64,127,128,2047,2048,2049,32767,65535,131071,262143,524287,1048575};
    std::array<std::array<float,64>,15> values{};
    for(size_t p=0;p<landmarks.size();++p){
        for(unsigned i=0;i<32;++i){const double angle=double(landmarks[p])/std::pow(8000000.0,double(2*i)/64);
            values[p][i]=float(std::cos(angle));values[p][32+i]=float(std::sin(angle));}
        Mimo26fDsaBuffer row{static_cast<uint8_t*>(rope.data)+landmarks[p]*64*4,64*4};upload(stream,row,values[p].data(),64*4);
    }
    for(uint32_t rows:{1u,2u,16u,64u,1024u})run_case(stream,rope,rows,1024,false);
    run_case(stream,rope,1,1048576,false);run_case(stream,rope,16,1024,true);
    cuda_check(cudaStreamSynchronize(stream),"final drain");release(rope);cuda_check(cudaStreamDestroy(stream),"destroy stream");
    std::printf("{\"verdict\":\"PASS_FUSED_DSA_QK_LEAF\",\"rank\":%d,\"cases\":%u,\"full_tensor_comparisons\":%u,\"logical_position_boundary\":1048575,\"physical_cache_boundary_tokens\":1048576,\"graph_live_metadata_replays\":2,\"full_rope_generation_qualified\":false,\"model_forward_qualified\":false}\n",rank,cases,comparisons);
    return 0;
}
