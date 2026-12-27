// libactivation_interleaved.so of the prefill bundle: run_activation_interleaved, the BF16
// SiLU-and-multiply of SGLang's run_activation (csrc/elementwise/activation.cuh, the kernel of
// the bundle's libactivation.so, which the dense runtime's BF16 MLP calls) over gate/up columns
// interleaved in runs of 8, the row order of DeepGEMM's Mega MoE weights ([gate 0..7, up 0..7,
// gate 8..15, up 8..15, ...]). Same signature as run_activation; libactivation.so itself is
// not rebuilt.
//
// Built with the flags of the release libactivation (the 2026-11-09 wide-nn basic record) and
// the archived SGLang header closure.
#include "activation.cuh"
#include <tvm/ffi/function.h>

namespace glm53f {

using namespace sglang;  // the SGLang headers' device, host and type helpers

// Gate and up columns alternate in runs of this many.
constexpr uint32_t kRun = 8;

// sglang::act_and_mul_kernel<T, kSiLU, kUsePDL, /*kFilterExpert=*/false> (out of place, no
// rounding, clamp or filter) with one change, the input column index: gate column c is read
// at 16 * (c / 8) + c % 8 of its row and up column c 8 past it. A thread still loads two
// vectors of 16 values and writes the same 16 outputs; each vector now holds 8 gate columns
// and the 8 up columns that go with them.
template <typename T, bool kUsePDL>
__global__ void interleaved_silu_and_mul_kernel(const __grid_constant__ sglang::ActivationParams params) {
  using namespace device;
  constexpr auto kVecSize = kMaxVecBytes / sizeof(T);
  static_assert(kVecSize == 2 * kRun, "a vector holds one run of gate and one of up columns");
  using vec_t = AlignedVector<T, kMaxVecBytes / sizeof(T)>;
  const auto num_vecs = params.hidden_dim / kVecSize;  // per token
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  const auto token_id = tid / num_vecs;

  if (token_id >= params.num_tokens) return;
  const auto offset = tid % num_vecs;
  const auto input_offset = token_id * (num_vecs * 2) + 2 * offset;
  const auto output_offset = tid;
  PDLWaitPrimary<kUsePDL>();
  const auto first = device::load_as<vec_t>(params.input, input_offset);
  const auto second = device::load_as<vec_t>(params.input, input_offset + 1);
  vec_t out;
#pragma unroll
  for (int i = 0; i < kVecSize; ++i) {
    float gate_f32 = fminf(device::cast<fp32_t>(i < kRun ? first[i] : second[i - kRun]), 10.0f);
    float up_f32 = fmaxf(fminf(device::cast<fp32_t>(i < kRun ? first[i + kRun] : second[i]), 10.0f), -10.0f);
    out[i] = device::cast<T>(sglang::apply_activation_f32<sglang::ActivationKind::kSiLU>(gate_f32) * up_f32);
  }
  device::store_as<vec_t>(params.out, out, output_offset);
  PDLTriggerSecondary<kUsePDL>();
}

template <typename T, bool kUsePDL>
struct InterleavedActivation {
  static constexpr auto kVecSize = device::kMaxVecBytes / sizeof(T);
  static constexpr auto kBlockSize = 256u;

  // ActivationKernel::launch for an out-of-place unfiltered SiLU, with the kernel above.
  static void run(const tvm::ffi::TensorView input, const tvm::ffi::TensorView out, std::string type) {
    using namespace host;
    RuntimeCheck(type == "silu", "the interleaved activation is SiLU only");

    auto N = SymbolicSize{"num_tokens"};
    auto D_in = SymbolicSize{"input_width"};
    auto D_out = SymbolicSize{"output_width"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({N, D_out}).with_dtype<T>().with_device(device_).verify(out);
    TensorMatcher({N, D_in})  //
        .with_dtype<T>()
        .with_device(device_)
        .verify(input);

    const auto hidden_size = static_cast<uint32_t>(D_out.unwrap());
    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    const auto device = device_.unwrap();
    if (num_tokens == 0) return;
    RuntimeCheck(hidden_size * 2 == D_in.unwrap(), "invalid activation dimension");
    RuntimeCheck(hidden_size % kVecSize == 0, "hidden size must be divisible by vector size");
    const auto num_total_items = num_tokens * (hidden_size / kVecSize);
    RuntimeCheck(num_total_items <= std::numeric_limits<uint32_t>::max(), "too many items for 32-bit indexing");
    const auto num_blocks = div_ceil(static_cast<uint32_t>(num_total_items), kBlockSize);
    const auto params = sglang::ActivationParams{
        .input = input.data_ptr(),
        .out = out.data_ptr(),
        .hidden_dim = hidden_size,
        .num_tokens = num_tokens,
        .expert_ids = nullptr,
        .expert_step = 1,
        .clamp_limit = 0.0f,
        .sorted_token_ids = nullptr,
        .num_tokens_post_padded = nullptr,
        .num_valid_tokens = 0,
    };
    const auto kernel = interleaved_silu_and_mul_kernel<T, kUsePDL>;
    LaunchKernel(num_blocks, kBlockSize, device).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace glm53f

TVM_FFI_DLL_EXPORT_TYPED_FUNC(run_activation_interleaved,
    (glm53f::InterleavedActivation<__nv_bfloat16, true>::run));
