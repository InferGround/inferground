/* dense_gemv_cabi.cpp - batched dense GEMV fp4 tensor-core C ABI (cell-4 D2a).
 *
 * Wraps cutlass GemvBlockScaled (examples/91_fp4_gemv form, ThreadShape 16x8,
 * fp4 e2m1 weights/activations with e4m3 block scales) behind a plain C ABI so
 * the ig-kernels crate can link it as a dylib exactly like the DeepGEMM C ABI
 * (IG_FP8_GEMM pattern). Built separately by scripts/dsv4/dense-gemv-build.sh
 * with CUDA 13 + the cutlass include path; IG_CUTLASS_PATH unset means this
 * translation unit is not built at all and the switch fails loud at run time.
 *
 * Contract (D2a review fix): `out` is plain f32 [batch * out_dim], batch-major.
 * A (the m x k matrix) is the fp4 WEIGHT tensor `w`; B (the k-vector) is the
 * fp4 ACTIVATION `x`; `w_scale`/`x_scale` are the kernel SFA/SFB layouts
 * produced by dense_gemv_quant.cu. The stock GemvEpilogueWithScalingFactor
 * stores D as packed fp4 plus an output scale stream aliased onto the same
 * buffer (it static-asserts ElementD == 4 bits, so it cannot express an f32
 * D), which would silently corrupt the f32 buffer the engine contract
 * declares; this file therefore carries a minimal f32 epilogue with the same
 * thread layout and output offsets instead.
 */
#include "dense_gemv_cabi.h"

#include <cstdio>
#include <cstdint>
#include <type_traits>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemv_blockscaled.h"
#include "cutlass/gemm/kernel/gemv_blockscaled.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/device_memory.h"
#include "cute/tensor.hpp"

namespace {

using ElementA = cutlass::float_e2m1_t;
using ElementSFA = cutlass::float_e4m3_t;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using ElementB = cutlass::float_e2m1_t;
using ElementSFB = cutlass::float_e4m3_t;
using ElementC = float;
using ElementD = float;
using LayoutD = cutlass::layout::ColumnMajor;
using ElementAccumulatorMainloop = cutlass::half_t;
using ElementAccumulator = float;
using ElementCompute = float;

constexpr int kVectorSize = 16;
constexpr int kElementsPerAccess = 128 / cutlass::sizeof_bits<ElementA>::value;
using ThreadShape = cutlass::gemm::GemmShape<16, 8>;
static_assert(kVectorSize == ThreadShape::kM, "vector size and thread in row should be equal");

// Plain-f32 epilogue for the gemv_blockscaled kernel (D2a review fix). The
// upstream GemvEpilogueWithScalingFactor stores D as packed e2m1 fp4 plus an
// SFD scale stream aliased onto the same output buffer (it static-asserts
// ElementD is 4 bits, so it cannot express an f32 D); the engine's dense
// projections write f32, so this epilogue stores the reduced accumulator as
// one f32 per (row, batch) at the same output offsets the fp4 form used.
// alpha/beta are applied to the accumulator and the C element (read from the
// destination) exactly like the stock epilogue's contract.
template <int kVectorSize_,
          typename ThreadShape_,
          typename ElementCompute_,
          typename ElementAccumulator_,
          typename ElementC_,
          typename ElementD_>
class GemvEpilogueF32 {
public:
  using ThreadShape = ThreadShape_;
  using ElementCompute = ElementCompute_;
  using ElementAccumulator = ElementAccumulator_;
  using ElementC = ElementC_;
  using ElementD = ElementD_;
  using LayoutOutput = cutlass::layout::ColumnMajor;
  using TensorRefD = cutlass::TensorRef<ElementD, LayoutOutput>;

  static constexpr int kVectorSize = kVectorSize_;
  static constexpr int kThreadsPerCol = ThreadShape::kM;
  static constexpr int kThreadsPerRow = ThreadShape::kN;
  static constexpr int kThreadCount = kThreadsPerCol * kThreadsPerRow;

  static_assert(kVectorSize == kThreadsPerCol, "vector size and threads per col should be equal");
  static_assert(std::is_same_v<ElementCompute, float>, "ElementCompute should be float type");
  static_assert(std::is_same_v<ElementAccumulator, float>, "ElementAccumulator should be float type");
  static_assert(std::is_same_v<ElementC, float> && std::is_same_v<ElementD, float>,
                "this epilogue stores plain f32 D (no fp4 output packing)");

  struct Params {
    TensorRefD tensor_d;
    ElementCompute alpha{0};
    ElementCompute beta{0};
    int64_t stride_d{0};  // output rows per batch member
  };

  struct SharedStorage {};

  Params const &params_;
  SharedStorage &shared_storage_;

  CUTLASS_HOST_DEVICE GemvEpilogueF32(Params const &params, SharedStorage &shared_storage)
      : params_(params)
      , shared_storage_(shared_storage)
  {}

  CUTLASS_DEVICE void operator()(ElementAccumulator frag_acc, ElementC frag_c, int batch_idx)
  {
    // One f32 per (row, batch): row = blockIdx.x * blockDim.y + threadIdx.y.
    // Every x-lane of a row holds the same reduced dot product after the
    // kernel's shuffle reduction, so lane 0 stores.
    if (threadIdx.x == 0) {
      const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
      const int64_t offset = row + static_cast<int64_t>(batch_idx) * params_.stride_d;
      ElementCompute d = ElementCompute(frag_acc) * params_.alpha +
                         ElementCompute(frag_c) * params_.beta;
      params_.tensor_d.at({static_cast<int>(offset), 0}) = static_cast<ElementD>(d);
    }
  }
};

using EpilogueOp = GemvEpilogueF32<kVectorSize, ThreadShape, ElementCompute, ElementAccumulator,
                                   ElementC, ElementD>;

using Gemv = cutlass::gemm::device::GemvBlockScaled<
    cutlass::gemm::kernel::GemvBlockScaled<ElementA, LayoutA, ElementB, ElementD,
                                           ElementAccumulatorMainloop, EpilogueOp,
                                           kElementsPerAccess>>;

// SF tensor geometry, matching the kernel's internal SF_blocks_by_M /
// SF_blocks_by_K: per batch member, SFA spans ceil(m/128) * ceil(k/64) * 512
// e4m3 and SFB spans ceil(k/64) * 512 (dense_gemv_quant.cu emits exactly
// these layouts).
constexpr int kBlkMN = 128;
constexpr int kBlkSF = 64;

int m_blks(int m) { return (m + kBlkMN - 1) / kBlkMN; }
int k_blks(int k) { return (k + kBlkSF - 1) / kBlkSF; }

}  // namespace

extern "C" int ig_dense_gemv_fp4_available(void) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1000)
    return 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 0;
    return prop.major >= 10 ? 1 : 0;
#endif
}

extern "C" int ig_dense_gemv_fp4_batched(float *out, const void *w, const void *w_scale,
                                         const void *x, const void *x_scale,
                                         uint32_t in_dim, uint32_t out_dim, uint32_t batch) {
    if (!out || !w || !w_scale || !x || !x_scale) return 1;
    if (in_dim == 0 || out_dim == 0 || batch == 0 || batch > 8) return 2;

    const int m = static_cast<int>(out_dim);
    const int k = static_cast<int>(in_dim);
    const int b = static_cast<int>(batch);

    const int mb = m_blks(m);
    const int kb = k_blks(k);
    const int batch_stride_SFA = mb * kb * 512;
    const int batch_stride_SFB = kb * 512;

    using StrideA = cutlass::gemm::TagToStrideA_t<LayoutA>;
    using StrideB = cutlass::gemm::TagToStrideB_t<LayoutB>;
    using StrideC = cutlass::gemm::TagToStrideC_t<LayoutA>;
    using StrideD = cutlass::gemm::TagToStrideC_t<LayoutD>;
    StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, b));
    StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(1, k, b));
    StrideC stride_c = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(m, 1, b));
    StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(m, 1, b));

    // A = the fp4 weight matrices (batch-major, m x k each), B = the fp4
    // activation vectors (batch-major, k each), SFA/SFB their scale tensors.
    auto ref_A = cutlass::TensorRef<ElementA, LayoutA>(
        const_cast<ElementA *>(reinterpret_cast<const ElementA *>(w)), LayoutA{});
    auto ref_B = cutlass::TensorRef<ElementB, LayoutB>(
        const_cast<ElementB *>(reinterpret_cast<const ElementB *>(x)), LayoutB{});
    auto ref_C = cutlass::TensorRef<ElementC, LayoutA>(
        reinterpret_cast<ElementC *>(out), LayoutA{});
    auto ref_D = cutlass::TensorRef<ElementD, LayoutD>(out, LayoutD{});

    const ElementCompute alpha{1.0f};
    const ElementCompute beta{0.0f};

    typename Gemv::Arguments arguments{
        cutlass::MatrixCoord{m, k},
        b,
        typename Gemv::EpilogueOutputOp::Params{ref_D, alpha, beta, m},
        ref_A, reinterpret_cast<const ElementB *>(x),
        reinterpret_cast<const ElementC *>(out),
        reinterpret_cast<ElementD *>(out),
        reinterpret_cast<const ElementSFA *>(w_scale),
        reinterpret_cast<const ElementSFB *>(x_scale),
        k,            // stride_A
        m * k,        // batch_stride_A
        k,            // batch_stride_B
        m,            // batch_stride_C
        m,            // batch_stride_D
        batch_stride_SFA,
        batch_stride_SFB,
        0 /* batch_stride_SFD: the f32 epilogue stores no output scales */};

    Gemv gemv_op;
    cutlass::Status status = gemv_op.can_implement(arguments);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "dense_gemv_fp4: can_implement failed (%d)\n", (int)status);
        return 3;
    }
    // D2a review fix: get_workspace_size is 0 for this kernel, but the cutlass
    // DeviceAllocation helper still cudaMalloc(0)s. A cudaMalloc inside a CUDA
    // graph capture is a hard error, so skip the allocation entirely when the
    // workspace is empty.
    size_t ws_size = Gemv::get_workspace_size(arguments);
    if (ws_size == 0) {
        status = gemv_op.initialize(arguments, nullptr);
    } else {
        cutlass::device_memory::allocation<uint8_t> workspace(ws_size);
        status = gemv_op.initialize(arguments, workspace.get());
    }
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "dense_gemv_fp4: initialize failed (%d)\n", (int)status);
        return 4;
    }
    status = gemv_op();
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "dense_gemv_fp4: launch failed (%d)\n", (int)status);
        return 5;
    }
    return 0;
}
