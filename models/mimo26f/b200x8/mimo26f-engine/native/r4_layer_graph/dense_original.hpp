// Adapted from vLLM 921ed7fa11c41b89ce36e81f50fb3b1c293dc8f7. Apache-2.0.
// Host glue only. Kernel templates are copied from the selected upstream pins.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>
namespace mimo26f_r4 {
using namespace cute;
template<class T> using enable_sm100_to_sm120=T;
template <class OutType, int ScaleGranularityM,
          int ScaleGranularityN, int ScaleGranularityK,
          class MmaTileShape, class ClusterShape,
          class EpilogueScheduler, class MainloopScheduler,
          bool swap_ab_ = false>
struct cutlass_3x_gemm_fp8_blockwise {
  static constexpr bool swap_ab = swap_ab_;
  using ElementAB = cutlass::float_e4m3_t;

  using ElementA = ElementAB;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutA_Transpose = typename cutlass::layout::LayoutTranspose<LayoutA>::type;
  static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;

  using ElementB = ElementAB;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutB_Transpose = typename cutlass::layout::LayoutTranspose<LayoutB>::type;
  static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;

  using ElementD = OutType;
  using LayoutD = cutlass::layout::RowMajor;
  using LayoutD_Transpose = typename cutlass::layout::LayoutTranspose<LayoutD>::type;
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

  using ElementC = void; // TODO: support bias
  using LayoutC = LayoutD;
  using LayoutC_Transpose = LayoutD_Transpose;
  static constexpr int AlignmentC = AlignmentD;

  using ElementAccumulator = float;
  using ElementCompute = float;
  using ElementBlockScale = float;

  using ScaleConfig = conditional_t<swap_ab,
      cutlass::detail::Sm100BlockwiseScaleConfig<
        ScaleGranularityM, ScaleGranularityN, ScaleGranularityK,
        cute::UMMA::Major::K, cute::UMMA::Major::MN>,
      cutlass::detail::Sm100BlockwiseScaleConfig<
        ScaleGranularityM, ScaleGranularityN, ScaleGranularityK,
        cute::UMMA::Major::MN, cute::UMMA::Major::K>>;

  // layout_SFA and layout_SFB cannot be swapped since they are deduced.
  using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
  using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());

  using ArchTag = cutlass::arch::Sm100;
  using OperatorClass = cutlass::arch::OpClassTensorOp;

  static constexpr auto RoundStyle = cutlass::FloatRoundStyle::round_to_nearest;
  using ElementScalar = float;
  using DefaultOperation = cutlass::epilogue::fusion::LinearCombination<ElementD, ElementCompute, ElementC, ElementScalar, RoundStyle>;
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      MmaTileShape,
      ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator,
      ElementCompute,
      ElementC,
      conditional_t<swap_ab, LayoutC_Transpose, LayoutC>,
      AlignmentC,
      ElementD,
      conditional_t<swap_ab, LayoutD_Transpose, LayoutD>,
      AlignmentD,
      EpilogueScheduler,
      DefaultOperation
  >::CollectiveOp;

  using StageCountType = cutlass::gemm::collective::StageCountAuto;
  using CollectiveMainloop = conditional_t<swap_ab,
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag,
          OperatorClass,
          ElementB,
          cute::tuple<LayoutB_Transpose, LayoutSFA>,
          AlignmentB,
          ElementA,
          cute::tuple<LayoutA_Transpose, LayoutSFB>,
          AlignmentA,
          ElementAccumulator,
          MmaTileShape,
          ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
          MainloopScheduler
      >::CollectiveOp,
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag,
          OperatorClass,
          ElementA,
          cute::tuple<LayoutA, LayoutSFA>,
          AlignmentA,
          ElementB,
          cute::tuple<LayoutB, LayoutSFB>,
          AlignmentB,
          ElementAccumulator,
          MmaTileShape,
          ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
          MainloopScheduler
      >::CollectiveOp>;

  using KernelType = enable_sm100_to_sm120<cutlass::gemm::kernel::GemmUniversal<
      Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>>;

  struct GemmKernel : public KernelType {};
};

}
// Model-local measurement C ABI over the unchanged selected vLLM template.
namespace mimo26f_r4_dense_ctx {
using namespace cute;
using Traits=mimo26f_r4::cutlass_3x_gemm_fp8_blockwise<cutlass::bfloat16_t,128,1,128,
    Shape<_128,_16,_128>,Shape<_1,_1,_1>,cutlass::epilogue::BlockwiseNoSmemWarpSpecialized1Sm,
    cutlass::gemm::KernelTmaWarpSpecializedBlockwise1SmSm100,true>;
using Kernel=typename Traits::GemmKernel;
using Gemm=cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
inline thread_local std::string last_error;
inline void check_named(cudaError_t status,const char* operation) {if(status!=cudaSuccess) throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(status));}
#define check(expression) check_named((expression),#expression)
inline void cutlass_check(cutlass::Status status) {if(status!=cutlass::Status::kSuccess) throw std::runtime_error(cutlassGetStatusString(status));}
inline bool geometry(int m,int n,int k) {
    if(m!=1) return false;
    constexpr int shapes[][2]={{128,6144},{576,6144},{2048,6144},{4096,2048},{6144,2048},{6144,12288},{6144,16384},{12288,6144},{16384,2048},{28672,512}};
    for(const auto& shape:shapes) if(n==shape[0] && k==shape[1]) return true;
    return false;
}
struct Span {const void* pointer;size_t bytes;};
inline void allocation(Span span,size_t required,int owner) {
    if(!span.pointer || span.bytes<required || reinterpret_cast<uintptr_t>(span.pointer)%16)
        throw std::invalid_argument("dense span extent, pointer or alignment mismatch");
    cudaPointerAttributes attributes{};check(cudaPointerGetAttributes(&attributes,span.pointer));
    if(attributes.type!=cudaMemoryTypeDevice || attributes.device!=owner)
        throw std::invalid_argument("dense span is not a device allocation on its owner");
    CUdeviceptr base=0;size_t bytes=0;
    const auto address=reinterpret_cast<CUdeviceptr>(span.pointer);
    const auto result=cuMemGetAddressRange(&base,&bytes,address);
    if(result!=CUDA_SUCCESS) {const char* message=nullptr;cuGetErrorString(result,&message);throw std::runtime_error(message?message:"dense allocation query failed");}
    if(address<base || address-base>bytes || span.bytes>bytes-(address-base))
        throw std::invalid_argument("dense declared view exceeds its actual device allocation");
}
inline bool overlap(Span left,Span right) {
    const auto a=reinterpret_cast<uintptr_t>(left.pointer),b=reinterpret_cast<uintptr_t>(right.pointer);
    if(left.bytes>std::numeric_limits<uintptr_t>::max()-a || right.bytes>std::numeric_limits<uintptr_t>::max()-b)
        throw std::invalid_argument("dense pointer interval overflow");
    return a<b+right.bytes && b<a+left.bytes;
}
struct Context {
    int owner=-1,sms=0;std::thread::id thread=std::this_thread::get_id();
    cudaEvent_t last=nullptr;bool have_last=false,poisoned=false;uint64_t launches=0;
    Context() {
        check(cudaGetDevice(&owner));int major=0,minor=0;
        check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,owner));
        check(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,owner));
        if(major!=10 || minor!=0) throw std::invalid_argument("dense context requires SM100 hardware");
        check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,owner));
        check(cudaEventCreateWithFlags(&last,cudaEventDisableTiming));
    }
    void identity() const {
        if(thread!=std::this_thread::get_id()) throw std::invalid_argument("dense context called on a foreign host thread");
        int current=-1;check(cudaGetDevice(&current));
        if(current!=owner) throw std::invalid_argument("dense context current device mismatch");
    }
    void finish() {
        identity();if(have_last) check(cudaEventSynchronize(last));
    }
    ~Context() {
        try {finish();check(cudaEventDestroy(last));}
        catch(const std::exception& error) {
            std::fprintf(stderr,"dense context final event drain failed: %s; aborting\n",error.what());std::abort();
        }
    }
    typename Kernel::Arguments arguments(int m,int n,int k,Span a,Span b,Span sa,Span sb,Span output) const {
        const auto stride_a=cutlass::make_cute_packed_stride(typename Kernel::StrideA{},make_shape(m,k,1));
        const auto stride_b=cutlass::make_cute_packed_stride(typename Kernel::StrideB{},make_shape(n,k,1));
        const auto stride_c=cutlass::make_cute_packed_stride(typename Kernel::StrideC{},make_shape(n,m,1));
        typename Kernel::MainloopArguments mainloop{};
        mainloop.ptr_A=static_cast<typename Traits::ElementAB const*>(b.pointer);mainloop.dA=stride_a;
        mainloop.ptr_B=static_cast<typename Traits::ElementAB const*>(a.pointer);mainloop.dB=stride_b;
        mainloop.ptr_SFA=static_cast<const float*>(sb.pointer);mainloop.ptr_SFB=static_cast<const float*>(sa.pointer);
        mainloop.layout_SFA=Traits::ScaleConfig::tile_atom_to_shape_SFA(make_shape(n,m,k,1));
        mainloop.layout_SFB=Traits::ScaleConfig::tile_atom_to_shape_SFB(make_shape(n,m,k,1));
        auto* out=static_cast<cutlass::bfloat16_t*>(const_cast<void*>(output.pointer));
        typename Kernel::EpilogueArguments epilogue{{},out,stride_c,out,stride_c};
        cutlass::KernelHardwareInfo hardware{};hardware.device_id=owner;hardware.sm_count=sms;
        return {cutlass::gemm::GemmUniversalMode::kGemm,make_shape(n,m,k,1),mainloop,epilogue,hardware};
    }
};
inline Context& context(void* opaque) {if(!opaque) throw std::invalid_argument("null dense context");return *static_cast<Context*>(opaque);}
} // namespace mimo26f_r4_dense_ctx
