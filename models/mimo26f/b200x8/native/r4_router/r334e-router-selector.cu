// Standalone prototype: SGLang 933853a3 warp selection, original valid arithmetic.
// In-place scores and explicit finite-row failure are not GPU-qualified yet.
// Apache-2.0 upstream; local finite-choice, explicit-live-mask adaptation.
// Original RN sigmoid, ordered eight-score sum and divide-then-scale are retained.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <math_constants.h>
__global__ void mimo26f_prototype_warp_selector(const float* hidden,const float* logits,const float* bias,float* all_scores,
                                         float* weights,uint32_t* indices,int rows) {
 const int row=blockIdx.x,lane=threadIdx.x;
 if(row>=rows)return;
 float score[8],choice[8];bool live[8];bool finite=true;
 for(int index=lane;index<6144;index+=32)finite=finite&&isfinite(hidden[row*6144+index]);
 #pragma unroll
 for(int i=0;i<8;++i) {
  const int expert=lane*4+(i%4)+(i/4)*128;
  const float value=logits[row*256+expert];
  score[i]=__fdiv_rn(1.0f,__fadd_rn(1.0f,expf(-value)));
  choice[i]=__fadd_rn(score[i],bias[expert]);live[i]=true;
  all_scores[row*256+expert]=score[i];finite=finite&&isfinite(value)&&isfinite(bias[expert])&&isfinite(score[i])&&isfinite(choice[i]);
 }
 if(!__all_sync(0xffffffff,finite)) {
  if(lane<8){weights[row*8+lane]=CUDART_NAN_F;indices[row*8+lane]=uint32_t(lane);}
  return;
 }
 float sum=0.0f;float selected_weights[8];uint32_t selected_ids[8];
 #pragma unroll
 for(int slot=0;slot<8;++slot) {
  int expert=256;float maximum=0.0f;
  #pragma unroll
  for(int i=0;i<8;++i) {
   const int id=lane*4+(i%4)+(i/4)*128;
   if(live[i]&&(expert==256||choice[i]>maximum)){maximum=choice[i];expert=id;}
  }
  #pragma unroll
  for(int mask=16;mask>0;mask/=2) {
   const float other=__shfl_xor_sync(0xffffffff,maximum,mask);
   const int other_id=__shfl_xor_sync(0xffffffff,expert,mask);
   if(expert==256||(other_id!=256&&(other>maximum||(other==maximum&&other_id<expert)))){maximum=other;expert=other_id;}
  }
  const int local=(expert/128)*4+(expert%4);
  const float unbiased=__shfl_sync(0xffffffff,score[local],(expert%128)/4);
  if(lane==0){selected_weights[slot]=unbiased;selected_ids[slot]=expert;sum=__fadd_rn(sum,unbiased);}
  #pragma unroll
  for(int i=0;i<8;++i)if(lane*4+(i%4)+(i/4)*128==expert)live[i]=false;
 }
 if(lane==0) {
  const float denom=__fadd_rn(sum,1e-20f);
  #pragma unroll
  for(int slot=0;slot<8;++slot){weights[row*8+slot]=__fmul_rn(__fdiv_rn(selected_weights[slot],denom),2.5f);indices[row*8+slot]=selected_ids[slot];}
 }
}
extern "C" int prototype_router_select(cudaStream_t stream,const float* hidden,float* logits,const float* bias,float* weights,uint32_t* indices,int rows) {
 if(!hidden||!logits||!bias||!weights||!indices||!(rows==1||rows==3||rows==32||rows==64))return int(cudaErrorInvalidValue);
 mimo26f_prototype_warp_selector<<<rows,32,0,stream>>>(hidden,logits,bias,logits,weights,indices,rows);
 return int(cudaPeekAtLastError());
}
