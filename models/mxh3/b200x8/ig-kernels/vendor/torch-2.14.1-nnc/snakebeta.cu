#define NAN __int_as_float(0x7fffffff)
#define POS_INFINITY __int_as_float(0x7f800000)
#define NEG_INFINITY __int_as_float(0xff800000)


template<typename T>
__device__ T maximum(T a, T b) {
  return isnan(a) ? a : (a > b ? a : b);
}

template<typename T>
__device__ T minimum(T a, T b) {
  return isnan(a) ? a : (a < b ? a : b);
}

extern "C" __global__
void fused_add_reciprocal_mul_sin_pow_mul_add(float* tx_7, float* talpha_1, float* tbeta_1, long long vSS_4, long long vSS_3, long long vSS_2, long long vx_7, float* aten_add_1) {
{
if ((long long)(threadIdx.x) + 512ll * (long long)(blockIdx.x)<(vSS_2 * vSS_3) * vSS_4 ? 1 : 0) {
    float tx_7_1 = __ldg(tx_7 + (((((long long)(threadIdx.x) + 512ll * (long long)(blockIdx.x)) / vSS_4) % vSS_3) * vx_7 + ((long long)(threadIdx.x) + 512ll * (long long)(blockIdx.x)) % vSS_4) + ((((long long)(threadIdx.x) + 512ll * (long long)(blockIdx.x)) / (vSS_3 * vSS_4)) * vSS_3) * vx_7);
    float talpha_1_1 = __ldg(talpha_1 + (((long long)(threadIdx.x) + 512ll * (long long)(blockIdx.x)) / vSS_4) % vSS_3);
    float v = __ldg(tbeta_1 + (((long long)(threadIdx.x) + 512ll * (long long)(blockIdx.x)) / vSS_4) % vSS_3);
    aten_add_1[(long long)(threadIdx.x) + 512ll * (long long)(blockIdx.x)] = tx_7_1 + (1.f / (v + 9.999999717180685e-10f)) * ((sinf(talpha_1_1 * tx_7_1)) * (sinf(talpha_1_1 * tx_7_1)));
  }}
}
