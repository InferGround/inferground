// Unmodified production kernel plus a measurement-only host loop.
#include "../mimo26f_w8a8_gemm.cu"
extern "C" int mimo26f_r4_original_many(cudaStream_t stream,const uint8_t* a,const float* sa,
    const uint8_t* b,const float* sb,float* output,int groups,const int* rows,int n,int k,int repeats) {
  if(groups<1 || groups>32 || !rows || repeats<1 || repeats>10000) return 0;
  for(int repeat=0;repeat<repeats;++repeat) {
    int64_t offset=0;
    for(int g=0;g<groups;++g) {
      if(rows[g]<0) return 0;
      if(rows[g] && !mimo26f_w8a8_gemm(stream,a+offset*k,sa+offset*(k/128),
          b+int64_t(g)*n*k,sb+int64_t(g)*((n+127)/128)*(k/128),output+offset*n,
          rows[g],k,n,k/128,k/128)) return 0;
      offset+=rows[g];
    }
  }
  return 1;
}
