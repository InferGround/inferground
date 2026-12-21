// Adapted from SGLang 933853a3f2632b10e0bf10d7ffd2f6f853f574fa. Apache-2.0.
#include "r4_common.cuh"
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
template<bool Swap> struct GroupPlan final:Plan {
  using Schedule=GroupSchedule<Swap>;
  using Layout=std::conditional_t<Swap,cutlass::layout::ColumnMajor,cutlass::layout::RowMajor>;
  using Traits=GroupTraits<cutlass::bfloat16_t,Schedule,Layout>;
  using Kernel=typename Traits::GemmKernel;
  using Gemm=typename Traits::Gemm;
  typename Kernel::Arguments args;
  void* workspace=nullptr;
  GroupPlan(int groups,const int* rows,int n,int k,const void* a,const void* b,
            const float* sa,const float* sb,void* output) {
    using F8=cutlass::float_e4m3_t;using BF16=cutlass::bfloat16_t;
    using StrideA=typename Traits::StrideA;using StrideB=typename Traits::StrideB;
    using StrideC=typename Traits::StrideC;
    using LSA=typename Schedule::LayoutSFA;using LSB=typename Schedule::LayoutSFB;
    using SC=typename Schedule::ScaleConfig;
    using PS=typename Traits::UnderlyingProblemShape;
    std::vector<PS> problems;
    std::vector<const F8*> ap,bp;
    std::vector<const float*> asp,bsp;
    std::vector<BF16*> dp;
    std::vector<StrideA> astrides;std::vector<StrideB> bstrides;std::vector<StrideC> cstrides;
    std::vector<LSA> las;std::vector<LSB> lbs;
    int64_t offset=0;
    for(int g=0;g<groups;++g) {
      int m=rows[g];int pm=Swap?n:m;int pn=Swap?m:n;
      problems.push_back(make_shape(pm,pn,k));
      const auto* aa=static_cast<const F8*>(a)+offset*k;
      const auto* bb=static_cast<const F8*>(b)+int64_t(g)*n*k;
      ap.push_back(Swap?bb:aa);bp.push_back(Swap?aa:bb);
      const auto* saa=sa+offset*(k/128);
      const auto* sbb=sb+int64_t(g)*(n/128)*(k/128);
      asp.push_back(Swap?sbb:saa);bsp.push_back(Swap?saa:sbb);
      dp.push_back(static_cast<BF16*>(output)+offset*n);
      astrides.push_back(cutlass::make_cute_packed_stride(StrideA{},make_shape(pm,k,1)));
      bstrides.push_back(cutlass::make_cute_packed_stride(StrideB{},make_shape(pn,k,1)));
      cstrides.push_back(cutlass::make_cute_packed_stride(StrideC{},make_shape(pm,pn,1)));
      las.push_back(SC::tile_atom_to_shape_SFA(make_shape(pm,pn,k,1)));
      lbs.push_back(SC::tile_atom_to_shape_SFB(make_shape(pm,pn,k,1)));
      offset+=m;
    }
    typename Kernel::MainloopArguments mainloop{upload(ap),upload(astrides),upload(bp),upload(bstrides),
                                               upload(asp),upload(las),upload(bsp),upload(lbs)};
    auto* strides=upload(cstrides);
    typename Kernel::EpilogueArguments epilogue{{},nullptr,strides,upload(dp),strides};
    cutlass::KernelHardwareInfo hw{};hw.device_id=device;hw.sm_count=sms;
    args={cutlass::gemm::GemmUniversalMode::kGrouped,{groups,upload(problems),nullptr},mainloop,epilogue,hw};
    cutlass_ok(Gemm::can_implement(args));workspace=allocate(Gemm::get_workspace_size(args));
  }
  void run(cudaStream_t stream) override {
    Gemm gemm;cutlass_ok(gemm.initialize(args,workspace,stream));cutlass_ok(gemm.run(stream));
  }
};
} // namespace mimo26f_r4
extern "C" int mimo26f_r4_create(int groups,const int* rows,int n,int k,const void* a,const void* b,
    const float* sa,const float* sb,void* output,void** opaque) {
  using namespace mimo26f_r4;
  try {
    if(!opaque) throw std::invalid_argument("null plan output");*opaque=nullptr;
    validate(groups,rows,n,k,a,b,sa,sb,output,true);
    int total=0;for(int g=0;g<groups;++g) total+=rows[g];
    if(!total) *opaque=new EmptyPlan();
    else if(total<=2048 && k>=2048) *opaque=new GroupPlan<true>(groups,rows,n,k,a,b,sa,sb,output);
    else *opaque=new GroupPlan<false>(groups,rows,n,k,a,b,sa,sb,output);
    last_error.clear();return 0;
  } catch(const std::exception& error) { last_error=error.what();return 1; }
}
