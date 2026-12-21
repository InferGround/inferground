// Ordinary-FP8 score qualification only; no full-model performance claim.
#include "mqa_score.h"
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
extern "C" int mimo26f_reference_mqa_preload(int);
extern "C" int mimo26f_reference_mqa_score(const Mimo26fMqaScore*);
extern "C" const char* mimo26f_reference_mqa_last_error(void);
extern "C" uint32_t mimo26f_reference_mqa_logits_stride(uint32_t);
extern "C" uint64_t mimo26f_reference_mqa_logits_bytes(uint32_t,uint32_t);
extern "C" uint64_t mimo26f_reference_mqa_schedule_bytes(uint32_t);

static void check(cudaError_t status,const char* operation){
    if(status!=cudaSuccess){std::fprintf(stderr,"MQA_CUDA_FAIL %s %s\n",operation,cudaGetErrorString(status));std::abort();}
}
static void abi(int status,const char* operation){
    if(status){std::fprintf(stderr,"MQA_ABI_FAIL %s %d production=%s reference=%s\n",operation,status,
        mimo26f_capacity_mqa_last_error(),mimo26f_reference_mqa_last_error());std::abort();}
}
static Mimo26fDsaBuffer allocate(uint64_t bytes){void* pointer=nullptr;check(cudaMalloc(&pointer,bytes),"allocate");return {pointer,bytes};}
static void upload(cudaStream_t stream,Mimo26fDsaBuffer target,const void* source,uint64_t bytes){
    if(bytes>target.bytes)std::abort();check(cudaMemcpyAsync(target.data,source,bytes,cudaMemcpyHostToDevice,stream),"upload");
}
static uint32_t bits(float value){uint32_t result;std::memcpy(&result,&value,4);return result;}
static unsigned mix(unsigned x){x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;x^=x>>16;return x;}
static int q_value(unsigned row,unsigned head,unsigned dim){const int values[]={1,2,-1,-2};return values[mix(row*419+head*131+dim*17)%4];}
static int k_value(unsigned token,unsigned dim){const int values[]={1,2,-1,-2};return values[mix(token*997+dim*43+31)%4];}
static uint8_t code(int value){switch(value){case 1:return 0x38;case 2:return 0x40;case -1:return 0xb8;case -2:return 0xc0;default:std::abort();}}
static float gate(unsigned row,unsigned head){return float((head%5+1)*(row%7+1))/128.0f;}
static float scale(unsigned token){return 1.0f/float(16U<<(token%4));}
static std::array<float,56*16> oracle(){
    std::array<float,56*16> result{};
    for(unsigned row=0;row<56;++row)for(unsigned token=0;token<16;++token){
        float sum=0;
        for(unsigned head=0;head<32;++head){int dot=0;for(unsigned dim=0;dim<128;++dim)dot+=q_value(row,head,dim)*k_value(token,dim);
            sum+=float(dot>0?dot:0)*gate(row,head);}
        result[row*16+token]=sum*scale(token);
    }
    return result;
}
static uint64_t compared=0;static unsigned cases=0,canaries=0;
static void run_case(cudaStream_t stream,const std::array<float,56*16>& truth,uint32_t rows,uint32_t columns,bool mixed){
    const uint64_t guard=256;
    auto q=allocate(uint64_t(rows)*32*128),k=allocate(uint64_t(columns)*128),sf=allocate(uint64_t(columns)*4),w=allocate(uint64_t(rows)*32*4);
    auto ks=allocate(rows*4),ke=allocate(rows*4);
    auto schedule=allocate(mimo26f_capacity_mqa_schedule_bytes(rows)),rschedule=allocate(mimo26f_reference_mqa_schedule_bytes(rows));
    const uint64_t out_bytes=mimo26f_capacity_mqa_logits_bytes(rows,columns),ref_bytes=mimo26f_reference_mqa_logits_bytes(rows,columns);
    auto output=allocate(out_bytes+2*guard),reference=allocate(ref_bytes+2*guard);
    std::vector<uint8_t> hq(q.bytes),hk(k.bytes);std::vector<float> hs(columns),hw(rows*32);
    std::vector<uint32_t> starts(rows,0),ends(rows,columns);
    for(unsigned row=0;row<rows;++row){
        for(unsigned head=0;head<32;++head){hw[row*32+head]=gate(row%56,head);
            for(unsigned dim=0;dim<128;++dim)hq[(row*32+head)*128+dim]=code(q_value(row%56,head,dim));}
        if(mixed){const unsigned request=row/4;starts[row]=request*2048+3;ends[row]=request*2048+2045+(row%4);}
        if(starts[row]>ends[row]||ends[row]>columns)std::abort();
    }
    for(unsigned token=0;token<columns;++token){hs[token]=scale(token%16);
        for(unsigned dim=0;dim<128;++dim)hk[size_t(token)*128+dim]=code(k_value(token%16,dim));}
    upload(stream,q,hq.data(),q.bytes);upload(stream,k,hk.data(),k.bytes);upload(stream,sf,hs.data(),sf.bytes);
    upload(stream,w,hw.data(),w.bytes);upload(stream,ks,starts.data(),ks.bytes);upload(stream,ke,ends.data(),ke.bytes);
    check(cudaMemsetAsync(output.data,0xa5,output.bytes,stream),"clear output with canaries");
    check(cudaMemsetAsync(reference.data,0xa5,reference.bytes,stream),"clear reference with canaries");
    Mimo26fMqaScore args{stream,rows,columns,out_bytes,q,k,sf,w,ks,ke,schedule,{static_cast<uint8_t*>(output.data)+guard,out_bytes}};
    Mimo26fMqaScore ref=args;ref.logits_budget_bytes=ref_bytes;ref.schedule_i32=rschedule;
    ref.logits_f32={static_cast<uint8_t*>(reference.data)+guard,ref_bytes};
    abi(mimo26f_capacity_mqa_score(&args),"score128");abi(mimo26f_reference_mqa_score(&ref),"score256");
    check(cudaStreamSynchronize(stream),"score completion");
    std::vector<uint8_t> actual(output.bytes),expected(reference.bytes);
    check(cudaMemcpy(actual.data(),output.data,output.bytes,cudaMemcpyDeviceToHost),"download production");
    check(cudaMemcpy(expected.data(),reference.data,reference.bytes,cudaMemcpyDeviceToHost),"download reference");
    for(auto* tensor:{&actual,&expected})for(uint64_t index=0;index<guard;++index){
        if((*tensor)[index]!=0xa5||(*tensor)[tensor->size()-guard+index]!=0xa5){
            std::fprintf(stderr,"MQA_CANARY_FAIL rows=%u columns=%u index=%llu\n",rows,columns,(unsigned long long)index);std::abort();}}
    canaries+=4;
    const auto* scores=reinterpret_cast<const float*>(actual.data()+guard);
    const auto* refs=reinterpret_cast<const float*>(expected.data()+guard);
    const auto stride=mimo26f_capacity_mqa_logits_stride(columns),rstride=mimo26f_reference_mqa_logits_stride(columns);
    for(unsigned row=0;row<rows;++row)for(unsigned token=starts[row];token<ends[row];++token){
        const float target=truth[(row%56)*16+token%16],value=scores[size_t(row)*stride+token],other=refs[size_t(row)*rstride+token];
        if(bits(value)!=bits(target)||bits(other)!=bits(target)){
            std::fprintf(stderr,"MQA_SCORE_FAIL rows=%u columns=%u mixed=%d row=%u key=%u actual=%a ref=%a oracle=%a bits=%08x/%08x/%08x\n",
                rows,columns,int(mixed),row,token,double(value),double(other),double(target),bits(value),bits(other),bits(target));std::abort();}
        ++compared;
    }
    for(auto buffer:{q,k,sf,w,ks,ke,schedule,rschedule,output,reference})check(cudaFree(buffer.data),"retire buffer after completion");
    ++cases;
}
int main(int argc,char** argv){
    if(argc!=2)return 2;const int rank=std::atoi(argv[1]);if(rank<0||rank>=8)return 2;
    check(cudaSetDevice(rank),"set rank");cudaStream_t stream=nullptr;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream");
    abi(mimo26f_capacity_mqa_preload(rank),"preload128");abi(mimo26f_reference_mqa_preload(rank),"preload256");
    const auto truth=oracle();
    run_case(stream,truth,1,2049,false);run_case(stream,truth,2,4096,false);run_case(stream,truth,16,8192,false);
    run_case(stream,truth,32,65536,false);run_case(stream,truth,1,1048576,false);run_case(stream,truth,1024,2049,false);
    run_case(stream,truth,16,8192,true);
    check(cudaStreamSynchronize(stream),"final completion");check(cudaStreamDestroy(stream),"destroy stream");
    std::printf("{\"verdict\":\"PASS_MQA_SCORE_LEAF\",\"rank\":%d,\"cases\":%u,\"semantic_scores_exact\":%llu,\"output_canaries\":%u,\"sms\":%u,\"shared_bytes\":%llu,\"physical_key_boundary_tokens\":1048576,\"graph_qualified\":false,\"paged_gather_qualified\":false,\"topk_qualified\":false,\"model_forward_qualified\":false}\n",
        rank,cases,(unsigned long long)compared,canaries,mimo26f_capacity_mqa_num_sms(),(unsigned long long)mimo26f_capacity_mqa_shared_bytes());
    return 0;
}
