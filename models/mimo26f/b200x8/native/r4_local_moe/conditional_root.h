// Model-private structural control. No model arithmetic or allocation ownership.
#pragma once
#include <cstddef>
#include <cstdint>
struct Mimo26fLocalRootConfig {
    uint32_t abi;
    int32_t rank;
    void* stream;
    void* context;
    uint32_t* phase_status;
    const uint32_t* record_status;
    const uint32_t* route_status;
    const uint32_t* gate_status;
    const uint32_t* down_status;
    const uint32_t* return_status;
    const uint32_t* finite_flag;
    void* boundary[6];
    void* dispatch;
    void* expert_pre;
    void* cores[75];
    void* expert_post;
    void* returned;
    void* finish;
};
static_assert(sizeof(Mimo26fLocalRootConfig)==768,"local root configuration ABI extent");
static_assert(offsetof(Mimo26fLocalRootConfig,phase_status)==24,"local root status ABI");
static_assert(offsetof(Mimo26fLocalRootConfig,boundary)==80,"local root boundary ABI");
static_assert(offsetof(Mimo26fLocalRootConfig,cores)==144,"local root source ABI");

// This checks declarations only. Actual owners and cudaMalloc extents are checked cold by CUDA.
static inline int mimo26f_local_root_geometry(const Mimo26fLocalRootConfig* c) noexcept {
    if(!c)return 1;
    if(c->abi!=1||c->rank<0||c->rank>=8||!c->stream||!c->context)return 2;
    const void* values[7]={c->phase_status,c->record_status,c->route_status,c->gate_status,
        c->down_status,c->return_status,c->finite_flag};
    const size_t sizes[7]={4,4,4,16,16,c->rank==0?4u:0u,4};
    for(size_t i=0;i<7;i++) {
        if(i==5&&c->rank!=0){if(values[i])return 3;continue;}
        auto first=reinterpret_cast<uintptr_t>(values[i]);
        if(!first||first%4||sizes[i]>UINTPTR_MAX-first)return 3;
        for(size_t j=0;j<i;j++)if(sizes[j]) {
            auto other=reinterpret_cast<uintptr_t>(values[j]);
            if(first<other+sizes[j]&&other<first+sizes[i])return 4;
        }
    }
    for(auto value:c->boundary)if(!value)return 5;
    for(size_t i=0;i<75;i++) {
        if(!c->cores[i])return 5;
        for(size_t j=0;j<i;j++)if(c->cores[j]==c->cores[i])return 6;
    }
    if(!c->dispatch||!c->expert_pre||!c->expert_post||!c->returned||!c->finish)return 5;
    return 0;
}

extern "C" {
int mimo26f_local_root_load() noexcept;
int mimo26f_local_root_create(const Mimo26fLocalRootConfig*,void**) noexcept;
int mimo26f_local_root_launch(void*,uint32_t) noexcept;
int mimo26f_local_root_drain(void*) noexcept;
int mimo26f_local_root_poison(void*) noexcept;
int mimo26f_local_root_identity(void*,uint64_t*,size_t) noexcept;
int mimo26f_local_root_destroy(void*) noexcept;
const char* mimo26f_local_root_error() noexcept;
}
