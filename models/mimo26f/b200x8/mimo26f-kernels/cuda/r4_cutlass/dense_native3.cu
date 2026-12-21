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
namespace mimo26f_r4_dense3_ctx {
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
    if(m!=1 && m!=3) return false;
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
cudaError_t prepare_native_scales();
struct Context {
    int owner=-1,sms=0;std::thread::id thread=std::this_thread::get_id();
    cudaEvent_t last=nullptr;bool have_last=false,poisoned=false;uint64_t pack_launches=0,gemm_launches=0;
    Context() {
        check(cudaGetDevice(&owner));int major=0,minor=0;
        check(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,owner));
        check(cudaDeviceGetAttribute(&minor,cudaDevAttrComputeCapabilityMinor,owner));
        if(major!=10 || minor!=0) throw std::invalid_argument("dense context requires SM100 hardware");
        check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,owner));
        // Resolve both CUDA entry points before accepting any borrowed work.
        check_named(prepare_native_scales(),"cudaFuncGetAttributes(pack_native_scales)");
        cudaFuncAttributes attributes{};
        check(cudaFuncGetAttributes(&attributes,cutlass::device_kernel<Kernel>));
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
void launch_native_scales(const uint32_t*,uint32_t*,int,int,int,cudaStream_t);
inline Context& context(void* opaque) {if(!opaque) throw std::invalid_argument("null dense context");return *static_cast<Context*>(opaque);}
} // namespace mimo26f_r4_dense3_ctx

extern "C" const char* mimo26f_r4_dense3_error() {return mimo26f_r4_dense3_ctx::last_error.c_str();}
extern "C" int mimo26f_r4_dense3_geometry(int m,int n,int k) {return mimo26f_r4_dense3_ctx::geometry(m,n,k)?0:1;}
extern "C" int mimo26f_r4_dense3_create(void** opaque) {
    using namespace mimo26f_r4_dense3_ctx;
    try {if(!opaque) throw std::invalid_argument("null dense context output");*opaque=nullptr;*opaque=new Context();last_error.clear();return 0;}
    catch(const std::exception& error) {last_error=error.what();return 1;}
}
extern "C" int mimo26f_r4_dense3_enqueue_native3(void* opaque,int m,int n,int k,
    const void* a,size_t a_bytes,const void* b,size_t b_bytes,const float* sa,size_t sa_bytes,
    const float* sb,size_t sb_bytes,float* packed_sa,size_t packed_sa_bytes,void* output,size_t output_bytes,void* caller_stream) {
    using namespace mimo26f_r4_dense3_ctx;
    Context* state=nullptr;bool armed=false;auto stream=static_cast<cudaStream_t>(caller_stream);
    try {
        auto& ctx=context(opaque);state=&ctx;ctx.identity();
        if(ctx.poisoned) throw std::invalid_argument("failed dense context cannot be reused");
        if(!geometry(m,n,k)) throw std::invalid_argument("native3 dense interface requires one or three rows and a frozen checkpoint geometry");
        if(!stream) throw std::invalid_argument("dense interface requires an explicit nonblocking stream");
        cudaStreamCaptureStatus capture{};check(cudaStreamIsCapturing(stream,&capture));
        if(capture!=cudaStreamCaptureStatusNone) throw std::invalid_argument("dense CPU descriptor interface refuses capture");
        int stream_owner=-1;check(cudaStreamGetDevice(stream,&stream_owner));
        if(stream_owner!=ctx.owner) throw std::invalid_argument("dense caller stream device mismatch");
        unsigned int flags=0;check(cudaStreamGetFlags(stream,&flags));
        if(!(flags&cudaStreamNonBlocking)) throw std::invalid_argument("dense caller stream must be nonblocking");
        Span av{a,a_bytes},bv{b,b_bytes},sav{sa,sa_bytes},sbv{sb,sb_bytes},pv{packed_sa,packed_sa_bytes},dv{output,output_bytes};
        const auto mm=static_cast<size_t>(m),mn=static_cast<size_t>(n),kk=static_cast<size_t>(k);
        allocation(av,mm*kk,ctx.owner);allocation(bv,mn*kk,ctx.owner);
        allocation(sav,mm*(kk/128)*sizeof(float),ctx.owner);allocation(pv,mm*(kk/128)*sizeof(float),ctx.owner);allocation(sbv,((mn+127)/128)*(kk/128)*sizeof(float),ctx.owner);
        allocation(dv,mm*mn*sizeof(cutlass::bfloat16_t),ctx.owner);
        for(const auto read:{av,bv,sav,sbv}) if(overlap(read,dv)) throw std::invalid_argument("dense output overlaps an input view");
        for(const auto other:{av,bv,sav,sbv,dv}) if(overlap(other,pv))
            throw std::invalid_argument("dense packed scale temporary overlaps another view");
        auto args=ctx.arguments(m,n,k,av,bv,pv,sbv,dv);cutlass_check(Gemm::can_implement(args));
        if(Gemm::get_workspace_size(args)!=0) throw std::invalid_argument("dense initial interface requires the qualified zero-workspace schedule");
        // From this point, any failure drains the submitted stream before an error
        // can release caller-owned input, weight, scale or output storage.
        armed=true;if(ctx.have_last) check(cudaStreamWaitEvent(stream,ctx.last,0));
        launch_native_scales(static_cast<const uint32_t*>(sav.pointer),static_cast<uint32_t*>(const_cast<void*>(pv.pointer)),m,n,k,stream);
        check(cudaGetLastError());++ctx.pack_launches;
        Gemm gemm;cutlass_check(gemm.initialize(args,nullptr,stream));cutlass_check(gemm.run(stream));++ctx.gemm_launches;
        check(cudaEventRecord(ctx.last,stream));ctx.have_last=true;
        last_error.clear();return 0;
    } catch(const std::exception& error) {
        if(armed) {
            state->poisoned=true;
            const auto drained=cudaStreamSynchronize(stream);
            if(drained!=cudaSuccess) {std::fprintf(stderr,"dense failure drain failed: %s; aborting\n",cudaGetErrorString(drained));std::abort();}
        }
        last_error=error.what();return 1;
    }
}
extern "C" int mimo26f_r4_dense3_finish(void* opaque) {
    using namespace mimo26f_r4_dense3_ctx;
    try {context(opaque).finish();last_error.clear();return 0;}
    catch(const std::exception& error) {last_error=error.what();return 1;}
}
extern "C" int mimo26f_r4_dense3_destroy(void* opaque) {
    using namespace mimo26f_r4_dense3_ctx;
    try {auto& ctx=context(opaque);ctx.identity();delete &ctx;last_error.clear();return 0;}
    catch(const std::exception& error) {last_error=error.what();return 1;}
}
extern "C" size_t mimo26f_r4_dense3_bytes(void*) {return 0;}
extern "C" int mimo26f_r4_dense3_api_version() {return 3;}
extern "C" uint64_t mimo26f_r4_dense3_pack_launches(void* opaque) {return opaque?static_cast<mimo26f_r4_dense3_ctx::Context*>(opaque)->pack_launches:0;}
extern "C" uint64_t mimo26f_r4_dense3_gemm_launches(void* opaque) {return opaque?static_cast<mimo26f_r4_dense3_ctx::Context*>(opaque)->gemm_launches:0;}
extern "C" uint64_t mimo26f_r4_dense3_launches(void* opaque) {
    if(!opaque) return 0;
    const auto& ctx=*static_cast<mimo26f_r4_dense3_ctx::Context*>(opaque);
    return ctx.pack_launches+ctx.gemm_launches;
}

#undef check
