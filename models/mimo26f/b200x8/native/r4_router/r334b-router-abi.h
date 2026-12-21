// Standalone component prototype; no production forward consumer.
#pragma once
#include <cstddef>
#include <cstdint>
struct RouterHandle {void* address;uint64_t generation;};
struct RouterError {uint32_t stage;int32_t cuda_status;int32_t blas_status;uint32_t poisoned;};
struct RouterResources {uint64_t workspace_bytes;uint64_t scratch_bytes;uint64_t calls;uint32_t caller_streams;uint32_t poisoned;};
extern "C" int router_context_create(int,const char*,RouterHandle*,RouterError*) noexcept;
extern "C" int router_context_route(RouterHandle,void*,const float*,const float*,const float*,float*,uint32_t*,uint32_t,RouterError*) noexcept;
extern "C" int router_context_resources(RouterHandle,RouterResources*,RouterError*) noexcept;
extern "C" int router_context_destroy(RouterHandle,RouterError*) noexcept;
extern "C" const char* router_context_error_name(uint32_t) noexcept;
