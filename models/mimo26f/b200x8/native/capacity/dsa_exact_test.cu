// Correctness qualification only; no full-model or performance claim.
#include "dsa_exact.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>
#include <filesystem>
#include <fstream>
#include <string>
extern "C" int mimo26f_reference_exact_select_preload(void);
extern "C" int mimo26f_reference_dsa_select_exact(const Mimo26fDsaSelect*);
static uint64_t gathered_bytes=0,selected_indices=0;
static unsigned exact_raw_cases=0,reference_self_exact_cases=0,equal_set_cases=0;
static uint64_t oracle_bad_indices=0,physical_bad_indices=0;static unsigned gather_cases=0,select_cases=0,canaries=0;
static void check(cudaError_t status,const char* operation){if(status!=cudaSuccess){std::fprintf(stderr,"DSA_SELECT_CUDA_FAIL %s %s\n",operation,cudaGetErrorString(status));std::abort();}}
static void abi(int status,const char* operation){if(status){std::fprintf(stderr,"DSA_SELECT_ABI_FAIL %s %d gather=%s select=%s\n",operation,status,mimo26f_capacity_gather_last_error(),mimo26f_capacity_exact_select_last_error());std::abort();}}
static Mimo26fDsaBuffer allocate(uint64_t bytes){void* pointer=nullptr;check(cudaMalloc(&pointer,bytes),"allocate");return {pointer,bytes};}
static void upload(cudaStream_t stream,Mimo26fDsaBuffer target,const void* source,uint64_t bytes){if(bytes>target.bytes)std::abort();check(cudaMemcpyAsync(target.data,source,bytes,cudaMemcpyHostToDevice,stream),"upload");}
struct Guarded {Mimo26fDsaBuffer allocation,view;};
static Guarded guarded(cudaStream_t stream,uint64_t bytes){auto buffer=allocate(bytes+512);check(cudaMemsetAsync(buffer.data,0xa5,buffer.bytes,stream),"clear guarded output");return {buffer,{static_cast<uint8_t*>(buffer.data)+256,bytes}};}
static std::vector<uint8_t> download(Mimo26fDsaBuffer buffer){std::vector<uint8_t> result(buffer.bytes);check(cudaMemcpy(result.data(),buffer.data,buffer.bytes,cudaMemcpyDeviceToHost),"download");return result;}
static std::vector<uint8_t> guarded_download(Guarded buffer){auto bytes=download(buffer.allocation);for(unsigned i=0;i<256;++i)if(bytes[i]!=0xa5||bytes[bytes.size()-256+i]!=0xa5){std::fprintf(stderr,"DSA_SELECT_CANARY_FAIL\n");std::abort();}canaries+=2;return {bytes.begin()+256,bytes.end()-256};}
static void same(const std::vector<uint8_t>& actual,const std::vector<uint8_t>& expected,const char* label){if(actual!=expected){size_t i=0;while(i<actual.size()&&i<expected.size()&&actual[i]==expected[i])++i;std::fprintf(stderr,"DSA_SELECT_MATRIX_FAIL %s at=%zu\n",label,i);std::abort();}}
static void release(Mimo26fDsaBuffer buffer){check(cudaFree(buffer.data),"retire after completion");}
static void gather_case(cudaStream_t stream,const std::vector<uint32_t>& lengths){
    const uint32_t sequences=lengths.size(),maximum=*std::max_element(lengths.begin(),lengths.end()),stride=(maximum+63)/64;
    std::vector<int32_t> cu(sequences+1),table(sequences*stride,-1);for(unsigned s=0;s<sequences;++s)cu[s+1]=cu[s]+lengths[s];
    const uint32_t logical_pages=std::accumulate(lengths.begin(),lengths.end(),0u,[](uint32_t sum,uint32_t len){return sum+(len+63)/64;}),cache_pages=logical_pages+2;
    unsigned ordinal=0;for(unsigned s=0;s<sequences;++s)for(unsigned p=0;p<(lengths[s]+63)/64;++p)table[s*stride+p]=cache_pages-1-ordinal++;
    std::vector<uint8_t> cache(size_t(cache_pages)*8448);for(size_t i=0;i<cache.size();++i)cache[i]=uint8_t(i*13+(i>>9)*17);
    std::vector<uint8_t> want_k(size_t(cu.back())*128),want_s(size_t(cu.back())*4);
    for(unsigned s=0;s<sequences;++s)for(unsigned token=0;token<lengths[s];++token){const uint64_t page=table[s*stride+token/64],dst=uint64_t(cu[s])+token;
        std::memcpy(want_k.data()+dst*128,cache.data()+page*8448+(token%64)*128,128);
        std::memcpy(want_s.data()+dst*4,cache.data()+page*8448+8192+(token%64)*4,4);}
    auto dc=allocate(cache.size()),dt=allocate(table.size()*4),du=allocate(cu.size()*4);auto dk=guarded(stream,want_k.size()),ds=guarded(stream,want_s.size());
    upload(stream,dc,cache.data(),dc.bytes);upload(stream,dt,table.data(),dt.bytes);upload(stream,du,cu.data(),du.bytes);
    Mimo26fDsaGather args{stream,sequences,uint32_t(cu.back()),maximum,stride,cache_pages*64,0,dc,dt,du,dk.view,ds.view};
    abi(mimo26f_capacity_dsa_gather(&args),"gather");check(cudaStreamSynchronize(stream),"gather completion");
    same(guarded_download(dk),want_k,"all gathered K bytes");same(guarded_download(ds),want_s,"all gathered scale bytes");
    gathered_bytes+=want_k.size()+want_s.size();++gather_cases;
    for(auto b:{dc,dt,du,dk.allocation,ds.allocation})release(b);
}
static void select_case(cudaStream_t stream,uint32_t rows,uint32_t columns,bool mixed,bool ties,bool negative=false,bool narrow=false){
    const uint32_t sequences=mixed?4:1,stride=(columns+63)/64,cache_pages=sequences*stride+2,score_stride=((columns+127)/128)*128+128;
    std::vector<int32_t> lengths(rows,columns),starts(rows,0),zero(rows,0),owners(rows,0),table(sequences*stride);
    for(unsigned s=0;s<sequences;++s)for(unsigned p=0;p<stride;++p)table[s*stride+p]=cache_pages-1-(s*stride+p);
    std::vector<float> scores(size_t(rows)*score_stride,10000000.0f);
    for(unsigned row=0;row<rows;++row){
        if(mixed){const unsigned lens[]={0,1,2048,2049,4095,8192};lengths[row]=lens[row%6];starts[row]=int32_t(row%7);owners[row]=row%sequences;}
        if(lengths[row]<0||starts[row]<0||uint64_t(starts[row])+lengths[row]>columns)std::abort();
        for(unsigned col=0;col<uint32_t(lengths[row]);++col){
            float value=ties?7.0f:float(row%2?lengths[row]-1-col:col);
            if(negative)value=-value;if(narrow)value=1.0f+value/2097152.0f;
            scores[size_t(row)*score_stride+starts[row]+col]=value;
        }
    }
    auto score=allocate(scores.size()*4),ref_score=allocate(scores.size()*4),len=allocate(rows*4),ks=allocate(rows*4),z=allocate(rows*4),ow=allocate(rows*4),pt=allocate(table.size()*4),status=allocate(4);
    auto raw=guarded(stream,uint64_t(rows)*2048*4),ref_raw=guarded(stream,uint64_t(rows)*2048*4),physical=guarded(stream,uint64_t(rows)*2048*4);
    upload(stream,score,scores.data(),score.bytes);upload(stream,ref_score,scores.data(),ref_score.bytes);upload(stream,len,lengths.data(),len.bytes);
    upload(stream,ks,starts.data(),ks.bytes);upload(stream,z,zero.data(),z.bytes);upload(stream,ow,owners.data(),ow.bytes);upload(stream,pt,table.data(),pt.bytes);
    check(cudaMemsetAsync(status.data,0,4,stream),"reset status after retirement");
    Mimo26fDsaSelect args{stream,rows,columns,score_stride,sequences,stride,cache_pages*64,score,len,ks,z,ow,pt,raw.view,physical.view,status};
    auto ref=args;ref.scores_f32=ref_score;ref.raw_indices_i32=ref_raw.view;
    abi(mimo26f_capacity_dsa_select_exact(&args),"select");abi(mimo26f_reference_dsa_select_exact(&ref),"direct original selector");
    check(cudaStreamSynchronize(stream),"selector completion");
    int32_t device_status=-1;check(cudaMemcpy(&device_status,status.data,4,cudaMemcpyDeviceToHost),"read sticky status");
    if(device_status){std::fprintf(stderr,"DSA_PHYSICAL_STATUS_FAIL %d\n",device_status);std::abort();}
    const auto bytes=guarded_download(raw),ref_a=guarded_download(ref_raw),mapped_bytes=guarded_download(physical);
    auto ref_b_guard=guarded(stream,uint64_t(rows)*2048*4);ref.raw_indices_i32=ref_b_guard.view;
    upload(stream,ref_score,scores.data(),ref_score.bytes);
    abi(mimo26f_reference_dsa_select_exact(&ref),"independent original self replay");
    check(cudaStreamSynchronize(stream),"original self replay completion");
    const auto ref_b=guarded_download(ref_b_guard);
    const bool raw_exact=bytes==ref_a&&ref_a==ref_b,reference_self_exact=ref_a==ref_b;
    exact_raw_cases+=raw_exact;reference_self_exact_cases+=reference_self_exact;
    const char* folder=std::getenv("IG_CAPACITY_OBSERVATION_DIR");if(!folder)std::abort();
    const auto directory=std::filesystem::path(folder)/("case-"+std::to_string(select_cases));
    if(!std::filesystem::create_directory(directory))std::abort();
    auto save=[&](const char* name,const void* data,uint64_t count){
        const auto path=directory/name;if(std::filesystem::exists(path))std::abort();
        std::ofstream stream(path,std::ios::binary);stream.write(static_cast<const char*>(data),count);stream.flush();if(!stream)std::abort();};
    save("production-raw.bin",bytes.data(),bytes.size());save("reference-a-raw.bin",ref_a.data(),ref_a.size());
    save("reference-b-raw.bin",ref_b.data(),ref_b.size());save("production-physical.bin",mapped_bytes.data(),mapped_bytes.size());
    save("scores.bin",scores.data(),scores.size()*4);
    std::ofstream metadata(directory/"metadata.json");
    metadata<<"{\"rows\":"<<rows<<",\"columns\":"<<columns<<",\"score_stride\":"<<score_stride
        <<",\"sequences\":"<<sequences<<",\"page_stride\":"<<stride<<",\"cache_tokens\":"<<cache_pages*64
        <<",\"negative\":"<<(negative?"true":"false")<<",\"narrow\":"<<(narrow?"true":"false")<<",\"mixed\":"<<(mixed?"true":"false")<<",\"ties\":"<<(ties?"true":"false");
    auto array=[&](const char* name,const std::vector<int32_t>& values){metadata<<",\""<<name<<"\":[";for(size_t i=0;i<values.size();++i){if(i)metadata<<',';metadata<<values[i];}metadata<<']';};
    array("lengths",lengths);array("starts",starts);array("owners",owners);array("page_table",table);
    bool sets_equal=true;uint64_t case_oracle_bad=0,case_physical_bad=0;
    const auto* indices=reinterpret_cast<const int32_t*>(bytes.data());const auto* mapped=reinterpret_cast<const int32_t*>(mapped_bytes.data());
    for(unsigned row=0;row<rows;++row){
        const unsigned valid=std::min(uint32_t(lengths[row]),2048u);std::vector<int32_t> first_set;
        for(const auto* tensor:{&bytes,&ref_a,&ref_b}){
            const auto* values=reinterpret_cast<const int32_t*>(tensor->data());std::vector<uint8_t> seen(lengths[row]);std::vector<int32_t> selected;
            for(unsigned col=0;col<2048;++col){const int32_t local=values[size_t(row)*2048+col];
                if(col<valid){
                    if(local<0||local>=lengths[row]){++case_oracle_bad;continue;}
                    if(seen[local])++case_oracle_bad;seen[local]=1;selected.push_back(local);
                    if(lengths[row]<=2048&&local!=int32_t(col))++case_oracle_bad;
                    const bool low_indices=ties||((bool(row%2))!=negative)||lengths[row]<=2048;
                    const int32_t expected=(low_indices?0:lengths[row]-2048)+int32_t(col);
                    if(local!=expected)++case_oracle_bad;
                }else if(local!=-1)++case_oracle_bad;
            }
            std::sort(selected.begin(),selected.end());
            if(tensor==&bytes)first_set=std::move(selected);else if(first_set!=selected)sets_equal=false;
        }
        for(unsigned col=0;col<2048;++col){const size_t index=size_t(row)*2048+col;const int32_t local=indices[index];int32_t expected=-1;
            if(local>=0&&local<lengths[row])expected=table[owners[row]*stride+uint32_t(local)/64]*64+local%64;
            if(mapped[index]!=expected)++case_physical_bad;
            ++selected_indices;
        }
    }
    equal_set_cases+=sets_equal;oracle_bad_indices+=case_oracle_bad;physical_bad_indices+=case_physical_bad;
    metadata<<",\"raw_exact\":"<<(raw_exact?"true":"false")<<",\"reference_self_exact\":"<<(reference_self_exact?"true":"false")
        <<",\"sets_equal\":"<<(sets_equal?"true":"false")<<",\"oracle_bad_indices\":"<<case_oracle_bad
        <<",\"physical_bad_indices\":"<<case_physical_bad<<"}\n";
    metadata.flush();if(!metadata)std::abort();
    std::fprintf(stderr,"OBSERVED_TOPK case=%u rows=%u columns=%u mixed=%d ties=%d raw_exact=%d reference_self_exact=%d sets_equal=%d oracle_bad=%llu physical_bad=%llu\n",
        select_cases,rows,columns,int(mixed),int(ties),int(raw_exact),int(reference_self_exact),int(sets_equal),(unsigned long long)case_oracle_bad,(unsigned long long)case_physical_bad);
    release(ref_b_guard.allocation);
    ++select_cases;for(auto b:{score,ref_score,len,ks,z,ow,pt,status,raw.allocation,ref_raw.allocation,physical.allocation})release(b);
}
int main(int argc,char** argv){
    if(argc!=2)return 2;const int rank=std::atoi(argv[1]);if(rank<0||rank>=8)return 2;check(cudaSetDevice(rank),"set rank");
    cudaStream_t stream=nullptr;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream");
    abi(mimo26f_capacity_gather_preload(rank),"preload gather");abi(mimo26f_capacity_exact_select_preload(rank),"preload select");abi(mimo26f_reference_exact_select_preload(),"preload original select");
    gather_case(stream,{1,63,64,65,127,128,129,255,256,257,511,512,513,2048,2049,8193});gather_case(stream,{1048576});
    select_case(stream,1,2048,false,false);select_case(stream,2,2049,false,false);select_case(stream,16,8192,false,false);
    select_case(stream,16,16384,false,false);select_case(stream,2,1048576,false,false);select_case(stream,17,8200,true,false);select_case(stream,2,1048576,false,true);
    select_case(stream,2,1048576,false,false,true,false);
    select_case(stream,2,1048576,false,false,false,true);
    check(cudaStreamSynchronize(stream),"final drain");check(cudaStreamDestroy(stream),"destroy stream");
    const bool passed=select_cases==9&&exact_raw_cases==9&&reference_self_exact_cases==9&&equal_set_cases==9&&oracle_bad_indices==0&&physical_bad_indices==0;
    std::printf("{\"verdict\":\"%s\",\"rank\":%d,\"gather_cases\":%u,\"gathered_bytes_exact\":%llu,\"select_cases\":%u,\"selected_indices_observed\":%llu,\"output_canaries\":%u,\"raw_exact_cases\":%u,\"reference_self_exact_cases\":%u,\"equal_set_cases\":%u,\"oracle_bad_indices\":%llu,\"physical_bad_indices\":%llu,\"model_forward_qualified\":false}\n",
        passed?"PASS_DSA_EXACT_SELECT_LEAF":"FAIL_DSA_EXACT_SELECT_LEAF",rank,gather_cases,(unsigned long long)gathered_bytes,select_cases,(unsigned long long)selected_indices,canaries,
        exact_raw_cases,reference_self_exact_cases,equal_set_cases,(unsigned long long)oracle_bad_indices,(unsigned long long)physical_bad_indices);
    return passed?0:1;
}
