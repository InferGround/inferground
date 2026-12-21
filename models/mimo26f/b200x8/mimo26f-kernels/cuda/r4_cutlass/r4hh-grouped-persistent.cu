#include <limits>
#include <memory>
#include <cuda.h>
// Adapted from SGLang 933853a3f2632b10e0bf10d7ffd2f6f853f574fa. Apache-2.0.
#include "r4ep-common.cuh"
namespace mimo26f_r4 {
template<typename OutType,typename ScheduleConfig,typename LayoutD> struct GroupTraits {
  using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
  using ElementA = cutlass::float_e4m3_t;
  using ElementB = cutlass::float_e4m3_t;
  using ElementC = OutType;
  using ElementD = ElementC;
  using ElementAccumulator = float;
  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = LayoutD;

  static constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
  static constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;
  static constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;

  using ArchTag = cutlass::arch::Sm100;
  using OperatorClass = cutlass::arch::OpClassTensorOp;
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      typename ScheduleConfig::MmaTileShape,
      typename ScheduleConfig::ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAccumulator,
      ElementAccumulator,
      void,
      LayoutC*,
      AlignmentC,
      ElementD,
      LayoutC*,
      AlignmentC,
      typename ScheduleConfig::EpilogueSchedule>::CollectiveOp;

  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag,
      OperatorClass,
      ElementA,
      cute::tuple<LayoutA*, typename ScheduleConfig::LayoutSFA*>,
      AlignmentA,
      ElementB,
      cute::tuple<LayoutB*, typename ScheduleConfig::LayoutSFB*>,
      AlignmentB,
      ElementAccumulator,
      typename ScheduleConfig::MmaTileShape,
      typename ScheduleConfig::ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
          sizeof(typename CollectiveEpilogue::SharedStorage))>,
      typename ScheduleConfig::KernelSchedule>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue, void>;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using UnderlyingProblemShape = ProblemShape::UnderlyingProblemShape;
  using StrideA = typename Gemm::GemmKernel::InternalStrideA;
  using StrideB = typename Gemm::GemmKernel::InternalStrideB;
  using StrideC = typename Gemm::GemmKernel::InternalStrideC;
  using StrideD = typename Gemm::GemmKernel::InternalStrideD;

};
// Schedule and grouped host argument construction follow the selected SGLang pin.
template<bool Swap> struct GroupSchedule;
template<> struct GroupSchedule<true> {
  using MmaTileShape=Shape<_256,_32,_128>;
  using ClusterShape=Shape<_2,_1,_1>;
  using KernelSchedule=cutlass::gemm::KernelPtrArrayTmaWarpSpecializedBlockwise2SmSm100;
  using EpilogueSchedule=cutlass::epilogue::PtrArrayTmaWarpSpecialized2Sm;
  using ScaleConfig=cutlass::detail::Sm100BlockwiseScaleConfig<128,1,128,cute::UMMA::Major::K,cute::UMMA::Major::K>;
  using LayoutSFA=decltype(ScaleConfig::deduce_layoutSFA());
  using LayoutSFB=decltype(ScaleConfig::deduce_layoutSFB());
};
template<> struct GroupSchedule<false> {
  using MmaTileShape=Shape<_128,_128,_128>;
  using ClusterShape=Shape<_1,_1,_1>;
  using KernelSchedule=cutlass::gemm::KernelPtrArrayTmaWarpSpecializedBlockwise1SmSm100;
  using EpilogueSchedule=cutlass::epilogue::PtrArrayTmaWarpSpecialized1Sm;
  using ScaleConfig=cutlass::detail::Sm100BlockwiseScaleConfig<1,128,128,cute::UMMA::Major::K,cute::UMMA::Major::K>;
  using LayoutSFA=decltype(ScaleConfig::deduce_layoutSFA());
  using LayoutSFB=decltype(ScaleConfig::deduce_layoutSFB());
};

struct PtrRange {
  uintptr_t first, last;
  PtrRange(const void* pointer,size_t bytes) {
    first=reinterpret_cast<uintptr_t>(pointer);
    if(!first || first%16 || bytes>std::numeric_limits<uintptr_t>::max()-first)
      throw std::invalid_argument("invalid pointer alignment or extent");
    last=first+bytes;
  }
  bool overlaps(const PtrRange& other) const {
    return first<other.last && other.first<last;
  }
  void check_device(int expected) const {
    cudaPointerAttributes attributes{};
    auto status=cudaPointerGetAttributes(&attributes,reinterpret_cast<const void*>(first));
    if(status!=cudaSuccess) {
      auto recorded=cudaGetLastError();
      if(recorded!=cudaSuccess && recorded!=status)
        throw std::runtime_error("unattributed CUDA pointer-query error");
      cuda_ok(status);
    }
    if(attributes.type!=cudaMemoryTypeDevice || attributes.device!=expected)
      throw std::invalid_argument("pointer does not belong to this device");
    CUdeviceptr base=0;size_t bytes=0;
    if(cuMemGetAddressRange(&base,&bytes,static_cast<CUdeviceptr>(first))!=CUDA_SUCCESS)
      throw std::invalid_argument("pointer has no supported cudaMalloc allocation range");
    if(first<base || last-first>bytes || first-base>bytes-(last-first))
      throw std::invalid_argument("tensor extent exceeds its allocation");
  }
};

template<bool Swap> struct PtrGroupPlan final:Plan {
  using Schedule=GroupSchedule<Swap>;
  using Layout=std::conditional_t<Swap,cutlass::layout::ColumnMajor,cutlass::layout::RowMajor>;
  using Traits=GroupTraits<cutlass::bfloat16_t,Schedule,Layout>;
  using Kernel=typename Traits::GemmKernel;
  using Gemm=typename Traits::Gemm;
  typename Kernel::Arguments args;
  void* workspace=nullptr;
  PtrGroupPlan(int groups,const int* rows,int n,int k,const void* const* a,
      const void* const* b,const float* const* sa,const float* const* sb,void* const* output) {
    using F8=cutlass::float_e4m3_t;using BF16=cutlass::bfloat16_t;
    using StrideA=typename Traits::StrideA;using StrideB=typename Traits::StrideB;
    using StrideC=typename Traits::StrideC;
    using LSA=typename Schedule::LayoutSFA;using LSB=typename Schedule::LayoutSFB;
    using SC=typename Schedule::ScaleConfig;
    using PS=typename Traits::UnderlyingProblemShape;
    std::vector<PS> problems;std::vector<const F8*> ap,bp;
    std::vector<const float*> asp,bsp;std::vector<BF16*> dp;
    std::vector<StrideA> astrides;std::vector<StrideB> bstrides;std::vector<StrideC> cstrides;
    std::vector<LSA> las;std::vector<LSB> lbs;
    for(int g=0;g<groups;++g) {
      int m=rows[g];if(!m)continue;
      int pm=Swap?n:m;int pn=Swap?m:n;
      problems.push_back(make_shape(pm,pn,k));
      const auto* aa=static_cast<const F8*>(a[g]);
      const auto* bb=static_cast<const F8*>(b[g]);
      ap.push_back(Swap?bb:aa);bp.push_back(Swap?aa:bb);
      asp.push_back(Swap?sb[g]:sa[g]);bsp.push_back(Swap?sa[g]:sb[g]);
      dp.push_back(static_cast<BF16*>(output[g]));
      astrides.push_back(cutlass::make_cute_packed_stride(StrideA{},make_shape(pm,k,1)));
      bstrides.push_back(cutlass::make_cute_packed_stride(StrideB{},make_shape(pn,k,1)));
      cstrides.push_back(cutlass::make_cute_packed_stride(StrideC{},make_shape(pm,pn,1)));
      las.push_back(SC::tile_atom_to_shape_SFA(make_shape(pm,pn,k,1)));
      lbs.push_back(SC::tile_atom_to_shape_SFB(make_shape(pm,pn,k,1)));
    }
    typename Kernel::MainloopArguments mainloop{upload(ap),upload(astrides),upload(bp),upload(bstrides),
                                               upload(asp),upload(las),upload(bsp),upload(lbs)};
    auto* strides=upload(cstrides);
    typename Kernel::EpilogueArguments epilogue{{},nullptr,strides,upload(dp),strides};
    cutlass::KernelHardwareInfo hw{};hw.device_id=device;hw.sm_count=sms;
    args={cutlass::gemm::GemmUniversalMode::kGrouped,{int(problems.size()),upload(problems),nullptr},mainloop,epilogue,hw};
    cutlass_ok(Gemm::can_implement(args));
    size_t requested=Gemm::get_workspace_size(args);
    if(requested>64*1024*1024 || allocated>64*1024*1024-requested)
      throw std::invalid_argument("metadata and workspace exceed the 64 MiB probe cap");
    workspace=allocate(requested);
  }
  void run(cudaStream_t stream) override {
    Gemm gemm;cutlass_ok(gemm.initialize(args,workspace,stream));cutlass_ok(gemm.run(stream));
  }
};
} // namespace mimo26f_r4

extern "C" int mimo26f_r4_create_ptr(int groups,const int* rows,int n,int k,
    const void* const* a,const void* const* b,const float* const* sa,
    const float* const* sb,void* const* output,void** opaque) {
  using namespace mimo26f_r4;
  try {
    if(!opaque)throw std::invalid_argument("null plan output");*opaque=nullptr;
    if(groups<1 || groups>64 || !rows || n<128 || n>131072 || n%128 ||
        k<128 || k>32768 || k%128)
      throw std::invalid_argument("invalid ptr-group geometry");
    int total=0;
    for(int g=0;g<groups;++g) {
      if(rows[g]<0 || rows[g]>512)throw std::invalid_argument("group row capacity exceeded");
      total+=rows[g];
    }
    if(total>8192)throw std::invalid_argument("logical problem row capacity exceeded");
    if(total && (!a || !b || !sa || !sb || !output))
      throw std::invalid_argument("missing host pointer table");
    std::vector<PtrRange> reads,writes;
    for(int g=0;g<groups;++g) {
      if(!rows[g])continue;
      reads.emplace_back(a[g],size_t(rows[g])*k);
      reads.emplace_back(b[g],size_t(n)*k);
      reads.emplace_back(sa[g],size_t(rows[g])*(k/128)*4);
      reads.emplace_back(sb[g],size_t(n/128)*(k/128)*4);
      writes.emplace_back(output[g],size_t(rows[g])*n*2);
    }
    for(size_t i=0;i<writes.size();++i) {
      for(size_t j=0;j<i;++j)if(writes[i].overlaps(writes[j]))
        throw std::invalid_argument("overlapping group outputs");
      for(const auto& read:reads)if(writes[i].overlaps(read))
        throw std::invalid_argument("group output aliases a read tensor");
    }
    int device=-1;cuda_ok(cudaGetDevice(&device));
    for(const auto& range:reads)range.check_device(device);
    for(const auto& range:writes)range.check_device(device);
    std::unique_ptr<Plan> pending;
    if(!total)pending=std::make_unique<EmptyPlan>();
    else if(total<=2048 && k>=2048)pending=std::make_unique<PtrGroupPlan<true>>(groups,rows,n,k,a,b,sa,sb,output);
    else pending=std::make_unique<PtrGroupPlan<false>>(groups,rows,n,k,a,b,sa,sb,output);
    // Pageable metadata copies use the default stream. Publish the plan only
    // after all initialization completes, before a nonblocking consumer stream.
    cuda_ok(cudaDeviceSynchronize());
    *opaque=pending.release();
    last_error.clear();return 0;
  } catch(const std::exception& error) {last_error=error.what();return 1;}
}

#include "r4hh-persistent-tail.cuh"
