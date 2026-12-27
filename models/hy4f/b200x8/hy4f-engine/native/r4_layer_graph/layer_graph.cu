// Host adapter only; original normal archive and complete Dense cubin supply all math.
#define CUTLASS_ENABLE_CUDA_HOST_ADAPTER 1
#include "dense_original.hpp"
#undef check
#include "dense_host.hpp"
#include "layer_family.hpp"
