/* H3 fmha closure: empty <cute/tensor.hpp> stand-in.
 *
 * KernelParams.h includes it under its TLLM_ENABLE_CUDA branch, but the host
 * closure never names a cute:: symbol - CUTE is used only by the device code
 * inside the prebuilt libraries and the cubin payloads. Intentionally empty.
 */
#pragma once
