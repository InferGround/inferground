/* ds-fmha shim: minimal stand-in for <cute/tensor.hpp>. The host-side
 * fmhaRunner/fmhaKernels closure includes it (via KernelParams.h's
 * TLLM_ENABLE_CUDA branch) but never uses cute:: symbols - only the device
 * code inside the prebuilt cubins does. Empty by design. */
#pragma once
