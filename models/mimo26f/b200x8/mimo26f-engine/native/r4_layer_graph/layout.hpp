// Generated named model-private scratch ABI; no opaque kernel parameter offsets.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
namespace mimo26f_layer_graph {
enum class Field: uint32_t {MoeInput,Routed,Snapshot,HiddenWarm,H1,Qa,QResid,Kva,Kpass,Payload,RotBf16,Q,IndexK,IndexRow,IndexBf16,HistoryPass,HistoryRot,HistoryLatent,HistoryRoped,Expanded,Attention,OutputProjection,SharedGate,SharedUp,SharedActivation,SharedOutput,LinearFp8,LinearScale,LinearBf16,WarmBlock,WarmTable,WarmParams,WarmIndices,WarmKeys,WarmValues,Count};
struct Span {void* pointer;size_t bytes;};
struct Placement {size_t offset,bytes;};
inline constexpr size_t kRoleBytes=8388608,kGuard=256,kLayoutBytes=788992;
inline constexpr std::array<Placement,35> kLayout{{{256,24576},{25344,24576},{50432,24576},{75520,24576},{100608,24576},{125696,8192},{134400,8192},{143104,2304},{145920,2048},{148480,1024},{150016,128},{150784,65536},{216832,512},{217856,272},{218880,256},{219648,1024},{221184,128},{221952,2048},{224512,256},{225280,114688},{340480,65536},{406528,24576},{431616,8192},{440320,8192},{449024,8192},{457728,24576},{482816,16384},{499712,512},{500736,57344},{558592,95328},{654592,256},{655360,16},{656128,512},{657152,65536},{723200,65536}}};
static_assert(kLayoutBytes<kRoleBytes,"Original values role capacity");
}
