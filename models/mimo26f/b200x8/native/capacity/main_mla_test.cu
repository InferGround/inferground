// Full-tensor leaf qualification only; no model weights or timing claim.
#include "main_mla.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
using B=Mimo26fDsaBuffer;
static unsigned comparisons=0,negative=0,canaries=0,cases=0;
static std::string output;
static void ck(cudaError_t s,const char *op){if(s){fprintf(stderr,"MAIN_CUDA_FAIL %s %s\n",op,cudaGetErrorString(s));std::abort();}}
static void abi(int s,const char *op){if(s){fprintf(stderr,"MAIN_ABI_FAIL %s %d\n",op,s);std::abort();}}
static B alloc(size_t n,cudaStream_t stream){void *p=nullptr;ck(cudaMalloc(&p,n+16),"allocate");ck(cudaMemsetAsync(p,0xa5,n+16,stream),"initialize with guard");return {p,n};}
static B sub(B b,size_t offset){if(offset>b.bytes)std::abort();return {static_cast<uint8_t*>(b.data)+offset,b.bytes-offset};}
static void upload(cudaStream_t s,B b,const void *src,size_t n){
    if(n>b.bytes)std::abort();void *p=nullptr;ck(cudaMallocHost(&p,n),"allocate retained upload");
    std::memcpy(p,src,n);ck(cudaMemcpyAsync(b.data,p,n,cudaMemcpyHostToDevice,s),"upload explicit stream");
    ck(cudaStreamSynchronize(s),"complete upload before retirement");ck(cudaFreeHost(p),"retire upload");
}
static std::vector<uint8_t> read(cudaStream_t s,B b){
    void *p=nullptr;ck(cudaMallocHost(&p,b.bytes),"allocate retained readback");
    ck(cudaMemcpyAsync(p,b.data,b.bytes,cudaMemcpyDeviceToHost,s),"readback explicit stream");
    ck(cudaStreamSynchronize(s),"complete readback");
    std::vector<uint8_t> v(static_cast<uint8_t*>(p),static_cast<uint8_t*>(p)+b.bytes);
    ck(cudaFreeHost(p),"retire readback");return v;
}
static void same(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,const char *label){
    ++comparisons;if(a==b)return;
    std::ofstream(output+"/actual.bin",std::ios::binary).write(reinterpret_cast<const char*>(a.data()),a.size());
    std::ofstream(output+"/expected.bin",std::ios::binary).write(reinterpret_cast<const char*>(b.data()),b.size());
    size_t i=0;while(i<a.size()&&i<b.size()&&a[i]==b[i])++i;
    fprintf(stderr,"MAIN_MATRIX_FAIL %s byte=%zu actual_bytes=%zu expected_bytes=%zu\n",label,i,a.size(),b.size());std::abort();
}
static void release(cudaStream_t s,B b){
    B tail{static_cast<uint8_t*>(b.data)+b.bytes,16};auto v=read(s,tail);
    if(!std::all_of(v.begin(),v.end(),[](auto x){return x==0xa5;})){fprintf(stderr,"MAIN_CANARY_FAIL\n");std::abort();}
    ++canaries;ck(cudaFree(b.data),"free after completion");
}
static std::vector<uint8_t> bytes(const std::vector<uint16_t>& v){auto p=reinterpret_cast<const uint8_t*>(v.data());return {p,p+v.size()*2};}
static void math_case(cudaStream_t s,B rope,uint32_t n){
    std::array<int64_t,15> landmarks{0,1,63,64,127,128,2047,2048,2049,32767,65535,131071,262143,524287,1048575};
    std::vector<int64_t> pos(n);for(uint32_t i=0;i<n;++i)pos[i]=landmarks[i%15];
    if(n==1)pos[0]=1048575;
    std::vector<uint16_t> q(size_t(n)*64*256),kv(n*576),a(size_t(n)*64*512);
    for(size_t i=0;i<q.size();++i)q[i]=uint16_t(0x3e80+(i*13)%384+((i%3==0)?0x8000:0));
    for(size_t i=0;i<kv.size();++i)kv[i]=uint16_t(0x3f00+(i*17)%256+((i%5==0)?0x8000:0));
    for(size_t i=0;i<a.size();++i)a[i]=uint16_t((i*31337+17)%65536);
    auto qp=alloc(q.size()*2,s),qr=alloc(q.size()*2,s),kp=alloc(kv.size()*2,s),kr=alloc(kv.size()*2,s);
    auto ap=alloc(a.size()*2,s),pp=alloc(pos.size()*8,s),out=alloc(size_t(n)*64*576*2,s),ref=alloc(out.bytes,s);
    upload(s,qp,q.data(),qp.bytes);upload(s,qr,q.data(),qr.bytes);upload(s,kp,kv.data(),kp.bytes);upload(s,kr,kv.data(),kr.bytes);
    upload(s,ap,a.data(),ap.bytes);upload(s,pp,pos.data(),pp.bytes);
    Mimo26fMainRope x{s,n,1048576,qp,kp,pp,rope},y=x;y.query=qr;y.kv_projection=kr;
    abi(mimo26f_capacity_main_rope(&x),"main rope");abi(mimo26f_reference_main_rope(&y),"direct original rope");
    ck(cudaStreamSynchronize(s),"finish math");auto qo=read(s,qp),ko=read(s,kp);
    same(qo,read(s,qr),"complete Q including untouched NoPE");same(ko,read(s,kr),"complete KV including untouched latent");
    auto qb=bytes(q),kb=bytes(kv);
    for(uint32_t t=0;t<n;++t){
        if(std::memcmp(ko.data()+t*1152,kb.data()+t*1152,1024))std::abort();
        for(unsigned h=0;h<64;++h)if(std::memcmp(qo.data()+(size_t(t)*64+h)*512,qb.data()+(size_t(t)*64+h)*512,384))std::abort();
    }
    Mimo26fMainConcat c{s,n,0,ap,qp,out},cr=c;cr.query=qr;cr.output=ref;
    abi(mimo26f_capacity_main_concat(&c),"main concat");abi(mimo26f_reference_main_concat(&cr),"direct original concat");
    ck(cudaStreamSynchronize(s),"finish concat");same(read(s,out),read(s,ref),"complete original concat");
    std::vector<uint8_t> expected(out.bytes);auto ab=bytes(a);
    for(uint32_t t=0;t<n;++t)for(unsigned h=0;h<64;++h){
        auto dst=expected.data()+(size_t(t)*64+h)*1152;
        std::memcpy(dst,ab.data()+(size_t(h)*n+t)*1024,1024);
        std::memcpy(dst+1024,qo.data()+(size_t(t)*64+h)*512+384,128);
    }
    same(read(s,out),expected,"independent head-major CPU concat");
    for(auto b:{qp,qr,kp,kr,ap,pp,out,ref})release(s,b);++cases;
}
static void copy_case(cudaStream_t s,uint32_t n,uint32_t tokens,uint32_t e){
    auto latent=alloc(size_t(n)*528*e,s),rope=alloc(size_t(n)*592*e,s),loc=alloc(n*8,s);
    auto cache=alloc(size_t(tokens)*576*e,s),out=alloc(size_t(n)*576*e,s),status=alloc(4,s);
    std::vector<uint8_t> l(latent.bytes),r(rope.bytes);for(size_t i=0;i<l.size();++i)l[i]=uint8_t(i*17+31);for(size_t i=0;i<r.size();++i)r[i]=uint8_t(i*43+7);
    std::vector<int64_t> locations(n);for(uint32_t i=0;i<n;++i)locations[i]=(uint64_t(i)*997+127)%tokens;if(n==1)locations[0]=tokens-1;
    auto sorted=locations;std::sort(sorted.begin(),sorted.end());if(std::adjacent_find(sorted.begin(),sorted.end())!=sorted.end())std::abort();
    upload(s,latent,l.data(),l.size());upload(s,rope,r.data(),r.size());upload(s,loc,locations.data(),loc.bytes);
    ck(cudaMemsetAsync(status.data,0,4,s),"clear completed status");
    Mimo26fMainStore a{s,n,tokens,e,0,528,592,latent,rope,loc,cache,status};
    abi(mimo26f_capacity_main_store(&a),"strided append");ck(cudaStreamSynchronize(s),"append complete");
    std::vector<uint8_t> expected(cache.bytes,0xa5),dense(out.bytes);
    for(uint32_t t=0;t<n;++t){auto dst=dense.data()+size_t(t)*576*e;
        std::memcpy(dst,l.data()+size_t(t)*528*e,512*e);std::memcpy(dst+512*e,r.data()+size_t(t)*592*e,64*e);
        std::memcpy(expected.data()+size_t(locations[t])*576*e,dst,576*e);}
    same(read(s,cache),expected,"entire physical cache including untouched rows");
    Mimo26fMainGather g{s,n,tokens,e,0,loc,cache,out,status};abi(mimo26f_capacity_main_gather(&g),"gather");
    same(read(s,out),dense,"complete gathered rows");same(read(s,status),std::vector<uint8_t>(4,0),"valid sticky status");
    auto bad=locations;bad.back()=-1;upload(s,loc,bad.data(),loc.bytes);
    abi(mimo26f_capacity_main_store(&a),"invalid-location append");same(read(s,cache),expected,"invalid append is atomic no-write");
    if(read(s,status)!=std::vector<uint8_t>{1,0,0,0})std::abort();++negative;
    upload(s,loc,locations.data(),loc.bytes);ck(cudaMemsetAsync(out.data,0x5a,out.bytes,s),"mark output");
    abi(mimo26f_capacity_main_gather(&g),"sticky refusal");same(read(s,out),std::vector<uint8_t>(out.bytes,0x5a),"sticky gather cannot publish");++negative;
    ck(cudaMemsetAsync(status.data,0,4,s),"reset only after completed readback");
    if(n>1){bad=locations;bad.back()=bad.front();upload(s,loc,bad.data(),loc.bytes);
        abi(mimo26f_capacity_main_store(&a),"duplicate append");same(read(s,cache),expected,"duplicate append is atomic no-write");
        if(read(s,status)!=std::vector<uint8_t>{2,0,0,0})std::abort();++negative;
        ck(cudaMemsetAsync(status.data,0,4,s),"reset completed status");
        abi(mimo26f_capacity_main_gather(&g),"duplicate gather allowed");auto duplicate=dense;
        std::memcpy(duplicate.data()+size_t(n-1)*576*e,duplicate.data(),576*e);same(read(s,out),duplicate,"duplicate read-only gather");
    }
    for(auto b:{latent,rope,loc,cache,out,status})release(s,b);++cases;
}
int main(int argc,char **argv){
    if(argc!=4)return 2;int rank=std::atoi(argv[1]);output=argv[3];
    ck(cudaSetDevice(rank),"set rank");cudaStream_t stream=nullptr;ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"nonblocking stream");
    abi(mimo26f_capacity_main_preload(rank),"cold preload original kernels");
    std::ifstream f(argv[2],std::ios::binary);if(!f)return 2;std::vector<uint8_t> table(size_t(1048576)*64*4);
    f.read(reinterpret_cast<char*>(table.data()),table.size());if(f.gcount()!=std::streamsize(table.size())||f.peek()!=EOF)return 2;
    auto rope=alloc(table.size(),stream);upload(stream,rope,table.data(),table.size());table.clear();table.shrink_to_fit();
    for(uint32_t n:{1u,2u,3u,16u,64u,128u,1024u}){math_case(stream,rope,n);copy_case(stream,n,8192,1);copy_case(stream,n,8192,2);}
    copy_case(stream,1,1048576,1);copy_case(stream,1,1048576,2);
    ck(cudaStreamSynchronize(stream),"last consumer");release(stream,rope);ck(cudaStreamDestroy(stream),"destroy stream");
    printf("{\"verdict\":\"PASS_MAIN_MLA_LEAVES\",\"rank\":%d,\"cases\":%u,\"complete_tensor_comparisons\":%u,\"negative_gates\":%u,\"canaries\":%u,\"logical_context\":1048576,\"max_query_rows\":1024,\"physical_cache_boundary_tokens\":1048576,\"full_model_qualified\":false}\n",rank,cases,comparisons,negative,canaries);return 0;
}
