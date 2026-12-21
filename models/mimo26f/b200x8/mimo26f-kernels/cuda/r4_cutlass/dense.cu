// Adapted from vLLM 921ed7fa11c41b89ce36e81f50fb3b1c293dc8f7. Apache-2.0.
#include "r4_common.cuh"
namespace mimo26f_r4 {
template<class T> using enable_sm100_to_sm120=T; // This probe targets SM100 only.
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

// C ABI host launcher derived from vLLM cutlass_gemm_caller_blockwise.
using DenseTraits=cutlass_3x_gemm_fp8_blockwise<cutlass::bfloat16_t,128,1,128,
    Shape<_128,_16,_128>,Shape<_1,_1,_1>,
    cutlass::epilogue::BlockwiseNoSmemWarpSpecialized1Sm,
    cutlass::gemm::KernelTmaWarpSpecializedBlockwise1SmSm100,true>;
struct DensePlan final:Plan {
  using Kernel=typename DenseTraits::GemmKernel;
  using Gemm=cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  typename Kernel::Arguments args;
  void* workspace=nullptr;
  DensePlan(int m,int n,int k,const void* a,const void* b,const float* sa,const float* sb,void* output) {
    using T=DenseTraits;
    auto stride_a=cutlass::make_cute_packed_stride(typename Kernel::StrideA{},make_shape(m,k,1));
    auto stride_b=cutlass::make_cute_packed_stride(typename Kernel::StrideB{},make_shape(n,k,1));
    auto stride_c=cutlass::make_cute_packed_stride(typename Kernel::StrideC{},make_shape(n,m,1));
    typename Kernel::MainloopArguments mainloop{};
    mainloop.ptr_A=static_cast<typename T::ElementAB const*>(b);
    mainloop.dA=stride_a;
    mainloop.ptr_B=static_cast<typename T::ElementAB const*>(a);
    mainloop.dB=stride_b;
    mainloop.ptr_SFA=sb;mainloop.ptr_SFB=sa;
    mainloop.layout_SFA=T::ScaleConfig::tile_atom_to_shape_SFA(make_shape(n,m,k,1));
    mainloop.layout_SFB=T::ScaleConfig::tile_atom_to_shape_SFB(make_shape(n,m,k,1));
    auto* out=static_cast<cutlass::bfloat16_t*>(output);
    typename Kernel::EpilogueArguments epilogue{{},out,stride_c,out,stride_c};
    cutlass::KernelHardwareInfo hw{};hw.device_id=device;hw.sm_count=sms;
    args={cutlass::gemm::GemmUniversalMode::kGemm,make_shape(n,m,k,1),mainloop,epilogue,hw};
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
    validate(groups,rows,n,k,a,b,sa,sb,output,false);
    *opaque=rows[0]?static_cast<Plan*>(new DensePlan(rows[0],n,k,a,b,sa,sb,output)):static_cast<Plan*>(new EmptyPlan());
    last_error.clear();return 0;
  } catch(const std::exception& error) { last_error=error.what();return 1; }
}
