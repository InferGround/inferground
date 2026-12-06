/* dense_lt_selftest_main.cpp - host driver for ig_dense_lt_selftest().
 *
 * CPU-only: the ABI selftest replays the descriptor derivation, the e4m3/q8_0
 * quantization reference and the numeric poles without touching a device, so
 * this binary runs in the sandbox (no GPU, no lease):
 *
 *   nvcc -O2 -std=c++17 -arch=sm_89 -o /tmp/dense_lt_selftest \
 *        models/dsv4/b200x8/ig-kernels/cuda/dense_lt_cabi.cu \
 *        models/dsv4/b200x8/ig-kernels/cuda/dense_lt_selftest_main.cpp \
 *        -lcublasLt -lcublas -lcudart
 *   /tmp/dense_lt_selftest
 *
 * Exit code = number of failed checks. English-only code.
 */
#include "dense_lt_cabi.h"

int main(int argc, char** argv) {
    const int verbose = (argc > 1 && argv[1][0] == 'v') ? 1 : 0;
    return ig_dense_lt_selftest(verbose);
}
