// G2 single-GPU gate for the paged decode scorer. For random FP8 page64 caches with
// shuffled physical pages, the paged scores of every row must equal, bit for bit inside
// [0, len), the ordinary scorer's scores over the gathered keys, and the exact selector
// must pick byte-identical raw and physical indices from both. Two known-error controls
// must be detected: a doubled key scale must change one score, and a key lifted to the
// top must change the selection.
//
// Test only (a measuring tool: not in the engine, not in a release asset). Extended for Hy4f's
// batch-invariance job (an internal GPU check), with host
// code only; the scorers, the gather and the selector are the production libraries:
//  * single-262144, a long row, after the source line's 19 cases (whose inputs are unchanged);
//  * prefill against decode: R query rows of one sequence scored together by the ordinary scorer
//    in the prefill layout (causal ends, one call) must equal, bit for bit inside each row's
//    [0, len), the same row scored alone by the paged scorer and alone by the ordinary scorer;
//  * the tie rule: with every key of the cache equal, a row selects exactly its lowest positions.
// The prefill cases stay inside the libraries' per-call extents (the ordinary scorer takes at most
// 1024 rows a call, as the engine splits a 4096-row chunk); a case they refuse is recorded with its
// error and the program goes on. --check-extents (no GPU, no CUDA call) prints every prefill case's
// extent check from the libraries' own host functions and exits 3 if one is refused (the job's
// preflight); INV2_EXTRA_PREFILL=KEYSxROWS appends a case (the rehearsal of a refused one).
#include "dsa_exact.h"
#include "mqa_paged.h"
#include "mqa_score.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr uint32_t page=64,page_bytes=8448,topk=2048,guard_bytes=4096;
uint64_t state=0x6a09e667f3bcc909ull;
uint64_t next(){uint64_t z=(state+=0x9e3779b97f4a7c15ull);z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;z=(z^(z>>27))*0x94d049bb133111ebull;return z^(z>>31);}
double unit(){return double(next()>>11)*(1.0/9007199254740992.0);}
uint8_t fp8(){for(;;){const uint8_t b=uint8_t(next());if((b&0x7f)!=0x7f)return b;}}
[[noreturn]] void die(const std::string& what){std::printf("{\"verdict\":\"FAIL_MQA_PAGED_G2\",\"error\":\"%s\"}\n",what.c_str());std::exit(1);}
void check(cudaError_t s,const char* what){if(s!=cudaSuccess)die(std::string(what)+": "+cudaGetErrorString(s));}
void call(int s,const char* what,const char* (*last)(void)){if(s!=0)die(std::string(what)+" returned "+std::to_string(s)+" "+last());}
struct Device{void* p=nullptr;uint64_t n=0;
    explicit Device(uint64_t bytes):n(bytes){check(cudaMalloc(&p,bytes?bytes:16),"cudaMalloc");}
    ~Device(){cudaFree(p);}
    Hy4fDsaBuffer at(uint64_t offset=0)const{return Hy4fDsaBuffer{static_cast<uint8_t*>(p)+offset,n-offset};}
    template<class T>void put(const std::vector<T>& v){check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice),"upload");}
    template<class T>std::vector<T> get(uint64_t count)const{std::vector<T> v(count);check(cudaMemcpy(v.data(),p,count*sizeof(T),cudaMemcpyDeviceToHost),"download");return v;}
};

struct Case{std::string name;std::vector<uint32_t> lengths;bool ties=false;bool all_ties=false;};
struct Outcome{bool scores_equal,selection_equal,status_zero,guard_intact,chunked_equal;uint32_t mismatched_rows;};

struct Fixture{
    Case c;uint32_t rows,max_len,page_stride,pages,total;
    std::vector<int32_t> table,cu,starts,ends,lengths,zero,owners;
    std::vector<uint8_t> cache,query;std::vector<float> weights;
    explicit Fixture(const Case& input):c(input){
        rows=uint32_t(c.lengths.size());max_len=0;total=0;uint32_t need=0;
        for(auto l:c.lengths){max_len=std::max(max_len,l);need+=(l+page-1)/page;}
        page_stride=(max_len+page-1)/page+1;pages=need+3;
        std::vector<int32_t> order(pages);for(uint32_t i=0;i<pages;++i)order[i]=int32_t(i);
        for(uint32_t i=pages-1;i>0;--i)std::swap(order[i],order[next()%(i+1)]);
        table.assign(size_t(rows)*page_stride,-1);uint32_t used=0;
        cu.push_back(0);
        for(uint32_t r=0;r<rows;++r){
            const uint32_t l=c.lengths[r];
            for(uint32_t p=0;p<(l+page-1)/page;++p)table[size_t(r)*page_stride+p]=order[used++];
            starts.push_back(int32_t(total));ends.push_back(int32_t(total+l));lengths.push_back(int32_t(l));
            zero.push_back(0);owners.push_back(int32_t(r));total+=l;cu.push_back(int32_t(total));
        }
        cache.resize(size_t(pages)*page_bytes);
        // One key and scale for the whole cache (drawn only for that case, so the other cases'
        // inputs are the source line's).
        uint8_t global_key[128]={};float global_scale=0;
        if(c.all_ties){for(auto& b:global_key)b=fp8();global_scale=float(std::ldexp(1.0+unit(),-6));}
        for(uint32_t p=0;p<pages;++p){
            uint8_t* base=cache.data()+size_t(p)*page_bytes;float* scales=reinterpret_cast<float*>(base+64*128);
            uint8_t shared_key[128];for(auto& b:shared_key)b=fp8();const float shared_scale=float(std::ldexp(1.0+unit(),-6));
            for(uint32_t t=0;t<page;++t){
                if(c.all_ties){for(uint32_t d=0;d<128;++d)base[t*128+d]=global_key[d];scales[t]=global_scale;continue;}
                for(uint32_t d=0;d<128;++d)base[t*128+d]=c.ties?shared_key[d]:fp8();
                scales[t]=c.ties?shared_scale:float(std::ldexp(1.0+unit(),-6-int(next()%4)));
            }
        }
        query.resize(size_t(rows)*32*128);for(auto& b:query)b=fp8();
        weights.resize(size_t(rows)*32);for(auto& w:weights)w=float((unit()*2-1)*0.125);
    }
};

struct Run{std::vector<float> gather_scores,paged_scores;std::vector<int32_t> gather_raw,gather_physical,paged_raw,paged_physical;
    uint32_t gather_stride,paged_stride;int32_t gather_status,paged_status;bool guard_intact;std::vector<float> chunked_scores;};

Run execute(const Fixture& f,cudaStream_t stream,bool chunked){
    Run out{};
    const uint32_t rows=f.rows;
    Device cache(f.cache.size()),table(f.table.size()*4),cu(f.cu.size()*4),starts(rows*4),ends(rows*4),lengths(rows*4),zero(rows*4),owners(rows*4);
    Device query(f.query.size()),weights(f.weights.size()*4),keys(uint64_t(f.total)*128),scales(uint64_t(f.total)*4);
    cache.put(f.cache);table.put(f.table);cu.put(f.cu);starts.put(f.starts);ends.put(f.ends);lengths.put(f.lengths);
    zero.put(f.zero);owners.put(f.owners);query.put(f.query);weights.put(f.weights);
    const uint64_t gather_bytes=hy4f_capacity_mqa_logits_bytes(rows,f.total);
    out.gather_stride=hy4f_capacity_mqa_logits_stride(f.total);
    out.paged_stride=hy4f_capacity_mqa_paged_logits_stride(f.max_len);
    const uint64_t paged_bytes=hy4f_capacity_mqa_paged_logits_bytes(rows,f.max_len);
    if(!gather_bytes||!paged_bytes)die("logits extent refused for "+f.c.name);
    Device gather_logits(gather_bytes),gather_schedule(hy4f_capacity_mqa_schedule_bytes(rows));
    Device paged_logits(paged_bytes+guard_bytes),paged_schedule(1280),chunk_logits(paged_bytes),chunk_schedule(1280);
    Device raw_a(uint64_t(rows)*topk*4),phys_a(uint64_t(rows)*topk*4),status_a(16),raw_b(uint64_t(rows)*topk*4),phys_b(uint64_t(rows)*topk*4),status_b(16);
    check(cudaMemset(paged_logits.p,0xa5,paged_bytes+guard_bytes),"guard fill");
    check(cudaMemset(status_a.p,0,16),"status");check(cudaMemset(status_b.p,0,16),"status");
    const Hy4fDsaGather gather{stream,rows,f.total,f.max_len,f.page_stride,f.pages*page,0,cache.at(),table.at(),cu.at(),keys.at(),scales.at()};
    call(hy4f_capacity_dsa_gather(&gather),"gather",hy4f_capacity_gather_last_error);
    const Hy4fMqaScore score{stream,rows,f.total,gather_bytes,query.at(),keys.at(),scales.at(),weights.at(),starts.at(),ends.at(),gather_schedule.at(),gather_logits.at()};
    call(hy4f_capacity_mqa_score(&score),"ordinary score",hy4f_capacity_mqa_last_error);
    const Hy4fMqaPaged paged{stream,rows,f.max_len,f.page_stride,f.pages,paged_bytes,query.at(),weights.at(),lengths.at(),table.at(),cache.at(),paged_schedule.at(),
        Hy4fDsaBuffer{paged_logits.p,paged_bytes}};
    call(hy4f_capacity_mqa_paged(&paged),"paged score",hy4f_capacity_mqa_paged_last_error);
    const Hy4fDsaSelect select_a{stream,rows,f.total,out.gather_stride,rows,f.page_stride,f.pages*page,gather_logits.at(),lengths.at(),starts.at(),zero.at(),owners.at(),table.at(),
        raw_a.at(),phys_a.at(),status_a.at()};
    call(hy4f_capacity_dsa_select_exact(&select_a),"gather selection",hy4f_capacity_exact_select_last_error);
    const Hy4fDsaSelect select_b{stream,rows,f.max_len,out.paged_stride,rows,f.page_stride,f.pages*page,Hy4fDsaBuffer{paged_logits.p,paged_bytes},lengths.at(),zero.at(),zero.at(),owners.at(),table.at(),
        raw_b.at(),phys_b.at(),status_b.at()};
    call(hy4f_capacity_dsa_select_exact(&select_b),"paged selection",hy4f_capacity_exact_select_last_error);
    if(chunked){
        const uint32_t half=rows/2;
        for(uint32_t part=0;part<2;++part){
            const uint32_t first=part?half:0,count=part?rows-half:half;
            const Hy4fMqaPaged piece{stream,count,f.max_len,f.page_stride,f.pages,uint64_t(count)*out.paged_stride*4,query.at(uint64_t(first)*32*128),weights.at(uint64_t(first)*32*4),
                lengths.at(uint64_t(first)*4),table.at(uint64_t(first)*f.page_stride*4),cache.at(),chunk_schedule.at(),chunk_logits.at(uint64_t(first)*out.paged_stride*4)};
            call(hy4f_capacity_mqa_paged(&piece),"chunked paged score",hy4f_capacity_mqa_paged_last_error);
        }
    }
    check(cudaStreamSynchronize(stream),"stream synchronize");
    out.gather_scores=gather_logits.get<float>(gather_bytes/4);
    const auto paged_all=paged_logits.get<uint8_t>(paged_bytes+guard_bytes);
    out.paged_scores.resize(paged_bytes/4);std::memcpy(out.paged_scores.data(),paged_all.data(),paged_bytes);
    out.guard_intact=true;for(uint64_t i=paged_bytes;i<paged_bytes+guard_bytes;++i)if(paged_all[i]!=0xa5)out.guard_intact=false;
    if(chunked)out.chunked_scores=chunk_logits.get<float>(paged_bytes/4);
    out.gather_raw=raw_a.get<int32_t>(uint64_t(rows)*topk);out.gather_physical=phys_a.get<int32_t>(uint64_t(rows)*topk);
    out.paged_raw=raw_b.get<int32_t>(uint64_t(rows)*topk);out.paged_physical=phys_b.get<int32_t>(uint64_t(rows)*topk);
    out.gather_status=status_a.get<int32_t>(1)[0];out.paged_status=status_b.get<int32_t>(1)[0];
    return out;
}

bool row_scores_equal(const Fixture& f,const Run& r,uint32_t row){
    return std::memcmp(r.gather_scores.data()+size_t(row)*r.gather_stride+f.starts[row],
                       r.paged_scores.data()+size_t(row)*r.paged_stride,size_t(f.lengths[row])*4)==0;
}
Outcome judge(const Fixture& f,const Run& r,bool chunked){
    Outcome o{true,true,true,r.guard_intact,true,0};
    for(uint32_t row=0;row<f.rows;++row)if(!row_scores_equal(f,r,row)){o.scores_equal=false;++o.mismatched_rows;}
    o.selection_equal=r.gather_raw==r.paged_raw&&r.gather_physical==r.paged_physical;
    o.status_zero=r.gather_status==0&&r.paged_status==0;
    if(chunked)for(uint32_t row=0;row<f.rows;++row)
        if(std::memcmp(r.chunked_scores.data()+size_t(row)*r.paged_stride,r.paged_scores.data()+size_t(row)*r.paged_stride,size_t(f.lengths[row])*4))o.chunked_equal=false;
    return o;
}
// Prefill against decode (P3): one sequence of `keys` keys and `rows` query rows at its last
// positions, row j attending [0, keys - rows + j]. The rows scored together by the ordinary scorer
// (row_starts 0, causal row_ends) against each row scored alone by it and by the paged scorer.
struct PrefillOutcome{bool score_alone,paged_alone;uint32_t score_mismatch,paged_mismatch;std::string error;};
struct PrefillCase{uint32_t keys,rows;};
std::vector<PrefillCase> prefill_cases(){
    std::vector<PrefillCase> c{{2048,128},{1024,1024},{4096,1024},{9000,1024},{65553,64}};
    if(const char* e=std::getenv("INV2_EXTRA_PREFILL")){
        unsigned k=0,r=0;if(std::sscanf(e,"%ux%u",&k,&r)==2)c.push_back(PrefillCase{k,r});
    }
    return c;
}
// Empty when every library call of the case is inside its extents (the libraries' host functions).
std::string extent_error(uint32_t keys,uint32_t rows){
    if(rows==0||rows>keys)return "rows must be 1.."+std::to_string(keys);
    if(!hy4f_capacity_mqa_logits_bytes(rows,keys)||!hy4f_capacity_mqa_schedule_bytes(rows))
        return "libmqa_score refuses "+std::to_string(rows)+" rows of "+std::to_string(keys)+" keys in one call";
    if(!hy4f_capacity_mqa_logits_bytes(1,keys))return "libmqa_score refuses one row of "+std::to_string(keys)+" keys";
    if(!hy4f_capacity_mqa_paged_logits_bytes(1,keys))return "libmqa_paged refuses one row of "+std::to_string(keys)+" keys";
    return "";
}
PrefillOutcome prefill_case(uint32_t keys,uint32_t rows,cudaStream_t stream){
    if(const std::string e=extent_error(keys,rows);!e.empty())return PrefillOutcome{false,false,0,0,e};
    const Fixture f(Case{"prefill",{keys}});
    std::vector<uint8_t> query(size_t(rows)*32*128);for(auto& b:query)b=fp8();
    std::vector<float> weights(size_t(rows)*32);for(auto& w:weights)w=float((unit()*2-1)*0.125);
    std::vector<int32_t> starts(rows,0),ends(rows);
    for(uint32_t j=0;j<rows;++j)ends[j]=int32_t(keys-rows+j+1);
    Device cache(f.cache.size()),table(f.table.size()*4),cu(f.cu.size()*4),dq(query.size()),dw(weights.size()*4),
        dstarts(uint64_t(rows)*4),dends(uint64_t(rows)*4),k(uint64_t(keys)*128),s(uint64_t(keys)*4);
    cache.put(f.cache);table.put(f.table);cu.put(f.cu);dq.put(query);dw.put(weights);dstarts.put(starts);dends.put(ends);
    const Hy4fDsaGather gather{stream,1,keys,keys,f.page_stride,f.pages*page,0,cache.at(),table.at(),cu.at(),k.at(),s.at()};
    call(hy4f_capacity_dsa_gather(&gather),"prefill gather",hy4f_capacity_gather_last_error);
    const uint64_t all_bytes=hy4f_capacity_mqa_logits_bytes(rows,keys);const uint32_t stride=hy4f_capacity_mqa_logits_stride(keys);
    const uint64_t one_bytes=hy4f_capacity_mqa_logits_bytes(1,keys);
    const uint64_t paged_bytes=hy4f_capacity_mqa_paged_logits_bytes(1,keys);
    Device all(all_bytes),all_schedule(hy4f_capacity_mqa_schedule_bytes(rows));
    const Hy4fMqaScore together{stream,rows,keys,all_bytes,dq.at(),k.at(),s.at(),dw.at(),dstarts.at(),dends.at(),all_schedule.at(),all.at()};
    call(hy4f_capacity_mqa_score(&together),"prefill score",hy4f_capacity_mqa_last_error);
    check(cudaStreamSynchronize(stream),"prefill synchronize");
    const std::vector<float> rows_together=all.get<float>(all_bytes/4);
    Device one(one_bytes),one_schedule(hy4f_capacity_mqa_schedule_bytes(1)),paged(paged_bytes),paged_schedule(1280),length(4);
    PrefillOutcome o{true,true,0,0,""};
    for(uint32_t j=0;j<rows;++j){
        const Hy4fMqaScore alone{stream,1,keys,one_bytes,dq.at(uint64_t(j)*32*128),k.at(),s.at(),dw.at(uint64_t(j)*32*4),
            dstarts.at(uint64_t(j)*4),dends.at(uint64_t(j)*4),one_schedule.at(),one.at()};
        call(hy4f_capacity_mqa_score(&alone),"row score",hy4f_capacity_mqa_last_error);
        length.put(std::vector<int32_t>{ends[j]});
        const Hy4fMqaPaged decode{stream,1,keys,f.page_stride,f.pages,paged_bytes,dq.at(uint64_t(j)*32*128),dw.at(uint64_t(j)*32*4),
            length.at(),table.at(),cache.at(),paged_schedule.at(),paged.at()};
        call(hy4f_capacity_mqa_paged(&decode),"row paged score",hy4f_capacity_mqa_paged_last_error);
        check(cudaStreamSynchronize(stream),"row synchronize");
        const std::vector<float> a=one.get<float>(one_bytes/4),b=paged.get<float>(paged_bytes/4);
        const float* t=rows_together.data()+size_t(j)*stride;const size_t n=size_t(ends[j]);
        if(std::memcmp(t,a.data(),n*4)){o.score_alone=false;++o.score_mismatch;}
        if(std::memcmp(t,b.data(),n*4)){o.paged_alone=false;++o.paged_mismatch;}
    }
    return o;
}
// The tie rule (P3): with every key equal, the row's selected raw indices are exactly its lowest
// min(length, topk) positions.
bool lowest_positions(const std::vector<int32_t>& raw,uint32_t row,uint32_t length){
    std::vector<int32_t> picked;
    for(uint32_t k=0;k<topk;++k){const int32_t i=raw[size_t(row)*topk+k];if(i>=0&&uint32_t(i)<length)picked.push_back(i);}
    std::sort(picked.begin(),picked.end());
    if(picked.size()!=std::min(length,topk))return false;
    for(size_t i=0;i<picked.size();++i)if(picked[i]!=int32_t(i))return false;
    return true;
}
// Byte offset of the scale of column `col` of row 0 inside the host cache.
size_t scale_offset(const Fixture& f,uint32_t col){
    const int32_t physical=f.table[col/page];return size_t(physical)*page_bytes+64*128+size_t(col%page)*4;
}
}

int main(int argc,char** argv){
    if(argc>1&&std::string(argv[1])=="--check-extents"){
        bool ok=true;std::string rows_json;
        for(const auto& c:prefill_cases()){
            const std::string e=extent_error(c.keys,c.rows);ok=ok&&e.empty();
            rows_json+=(rows_json.empty()?"":",")+std::string("{\"keys\":")+std::to_string(c.keys)+",\"rows\":"+std::to_string(c.rows)+
                ",\"ok\":"+(e.empty()?"true":"false")+",\"error\":\""+e+"\"}";
        }
        std::printf("{\"extents\":[%s],\"verdict\":\"%s\"}\n",rows_json.c_str(),ok?"EXTENTS_OK":"EXTENTS_REFUSED");
        return ok?0:3;
    }
    check(cudaSetDevice(0),"cudaSetDevice");
    call(hy4f_capacity_gather_preload(0),"gather preload",hy4f_capacity_gather_last_error);
    call(hy4f_capacity_exact_select_preload(0),"selector preload",hy4f_capacity_exact_select_last_error);
    call(hy4f_capacity_mqa_preload(0),"ordinary score preload",hy4f_capacity_mqa_last_error);
    call(hy4f_capacity_mqa_paged_preload(0),"paged score preload",hy4f_capacity_mqa_paged_last_error);
    cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"stream");
    const std::vector<uint32_t> lens{1,63,64,65,255,256,257,2047,2048,2049,9000,65553};
    std::vector<Case> cases;
    for(auto l:lens)cases.push_back(Case{"single-"+std::to_string(l),{l}});
    for(uint32_t rows:{4u,5u,16u,31u,32u}){
        Case c{"rows-"+std::to_string(rows),{}};
        for(uint32_t r=0;r<rows;++r)c.lengths.push_back(lens[(r+rows)%lens.size()]);
        cases.push_back(c);
    }
    cases.push_back(Case{"ties-5",{2048,2049,9000,64,257},true});
    cases.push_back(Case{"decode-32x9k",std::vector<uint32_t>(32,9000)});
    cases.push_back(Case{"single-262144",{262144}});
    bool pass=true;std::string rows_json;
    for(const auto& c:cases){
        const Fixture f(c);const bool chunked=f.rows>=4;
        const Run r=execute(f,stream,chunked);const Outcome o=judge(f,r,chunked);
        const bool ok=o.scores_equal&&o.selection_equal&&o.status_zero&&o.guard_intact&&o.chunked_equal;pass=pass&&ok;
        char row[512];std::snprintf(row,sizeof(row),"%s{\"case\":\"%s\",\"rows\":%u,\"keys\":%u,\"scores_equal\":%s,\"mismatched_rows\":%u,\"selection_equal\":%s,\"status_zero\":%s,\"guard_intact\":%s,\"chunked_equal\":%s}",
            rows_json.empty()?"":",",c.name.c_str(),f.rows,f.total,o.scores_equal?"true":"false",o.mismatched_rows,o.selection_equal?"true":"false",
            o.status_zero?"true":"false",o.guard_intact?"true":"false",o.chunked_equal?"true":"false");
        rows_json+=row;
    }
    // Known-error controls on one 9000-token row: the comparison must not be vacuous.
    Fixture base(Case{"control",{9000}});const Run reference=execute(base,stream,false);
    uint32_t positive=UINT32_MAX,unselected=UINT32_MAX;
    std::vector<bool> chosen(9000,false);for(uint32_t k=0;k<topk;++k){const int32_t i=reference.paged_raw[k];if(i>=0&&i<9000)chosen[size_t(i)]=true;}
    for(uint32_t col=0;col<9000;++col){
        const float s=reference.paged_scores[col];
        if(s>0&&positive==UINT32_MAX)positive=col;
        if(s>0&&!chosen[col])unselected=col;
    }
    if(positive==UINT32_MAX||unselected==UINT32_MAX)die("control needs a positive and an unselected positive score");
    Fixture doubled=base;float* scale=reinterpret_cast<float*>(doubled.cache.data()+scale_offset(doubled,positive));*scale*=2;
    const Run changed=execute(doubled,stream,false);
    const bool score_control=std::memcmp(changed.paged_scores.data(),reference.paged_scores.data(),size_t(9000)*4)!=0&&
        changed.paged_scores[positive]!=reference.paged_scores[positive];
    Fixture lifted=base;scale=reinterpret_cast<float*>(lifted.cache.data()+scale_offset(lifted,unselected));*scale*=65536;
    const Run moved=execute(lifted,stream,false);
    const bool selection_control=moved.paged_raw!=reference.paged_raw&&moved.gather_raw!=reference.gather_raw&&
        moved.paged_raw==moved.gather_raw;
    pass=pass&&score_control&&selection_control;
    // P3 additions.
    bool p3=true;std::string prefill_json,ties_json;
    for(const auto& c:prefill_cases()){
        const PrefillOutcome o=prefill_case(c.keys,c.rows,stream);p3=p3&&o.error.empty()&&o.score_alone&&o.paged_alone;
        char row[512];std::snprintf(row,sizeof(row),"%s{\"keys\":%u,\"rows\":%u,\"equal_score_alone\":%s,\"equal_paged_alone\":%s,\"mismatched_rows_score\":%u,\"mismatched_rows_paged\":%u,\"error\":\"%s\"}",
            prefill_json.empty()?"":",",c.keys,c.rows,o.score_alone?"true":"false",o.paged_alone?"true":"false",o.score_mismatch,o.paged_mismatch,o.error.c_str());
        prefill_json+=row;
    }
    {
        const Fixture f(Case{"ties-all",{9000,2049,2048,257,64},false,true});const Run r=execute(f,stream,false);
        const Outcome o=judge(f,r,false);p3=p3&&o.selection_equal&&o.status_zero;
        for(uint32_t row=0;row<f.rows;++row){
            const bool lowest=lowest_positions(r.paged_raw,row,uint32_t(f.lengths[row]))&&lowest_positions(r.gather_raw,row,uint32_t(f.lengths[row]));
            p3=p3&&lowest;
            char item[160];std::snprintf(item,sizeof(item),"%s{\"row\":%u,\"length\":%d,\"lowest_positions\":%s}",
                ties_json.empty()?"":",",row,f.lengths[row],lowest?"true":"false");
            ties_json+=item;
        }
    }
    std::printf("{\"verdict\":\"%s\",\"cases\":[%s],\"score_control_detected\":%s,\"selection_control_detected\":%s,\"shared_bytes\":%llu,"
        "\"p3_verdict\":\"%s\",\"prefill\":[%s],\"ties\":[%s]}\n",
        pass?"PASS_MQA_PAGED_G2":"FAIL_MQA_PAGED_G2",rows_json.c_str(),score_control?"true":"false",selection_control?"true":"false",
        (unsigned long long)hy4f_capacity_mqa_paged_shared_bytes(),p3?"PASS_P3":"FAIL_P3",prefill_json.c_str(),ties_json.c_str());
    return pass&&p3?0:1;
}
