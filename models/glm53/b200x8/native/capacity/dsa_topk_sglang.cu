// SGLang 1.0.0's kernels, unmodified (native/vendor/sglang_topk), with its own dispatch.
#include "dsa_topk_sglang.h"
#include <deepseek_v4/topk_v2.cuh>
#include <occupancy/cluster_probe.cuh>
static_assert(SGL_TOPK_MODE==2&&SUPPORT_CLUSTER&&sglang::kMaxTopK>=2048);
namespace {
using namespace sglang;
constexpr uint32_t kTop=2048;
// Scores come from an ordinary launch, so none of these kernels waits on a programmatic dependency.
constexpr auto window_kernel=topk_ragged_kernel<false>;
constexpr auto cluster16_kernel=topk_small_batch_cluster_kernel<false,TopKMode::INDICES,16,1>;
constexpr auto cluster8_kernel=topk_small_batch_cluster_kernel<false,TopKMode::INDICES,8,2>;
constexpr uint32_t kClusterSmem=kMaxTopK*sizeof(int32_t);
template<typename Kernel,typename Params>
cudaError_t launch(Kernel kernel,dim3 grid,uint32_t cluster,uint32_t smem,cudaStream_t stream,const Params& params){
    cudaLaunchAttribute attribute{};attribute.id=cudaLaunchAttributeClusterDimension;attribute.val.clusterDim={1,cluster,1};
    cudaLaunchConfig_t config{};config.gridDim=grid;config.blockDim=kBlockSize;config.dynamicSmemBytes=smem;config.stream=stream;
    if(cluster){config.attrs=&attribute;config.numAttrs=1;}
    return cudaLaunchKernelEx(&config,kernel,params);
}
}
cudaError_t glm53_dsa_topk_sglang_preload(void){
    // The cluster counts are compiled in; the device has to agree.
    try{
        if(get_max_active_clusters(8,2)!=kNumPersistentClusters||get_max_active_clusters(16,1)!=kMaxCluster16BatchSize)return cudaErrorNotSupported;
    }catch(...){return cudaErrorNotSupported;}
    const void* wide=reinterpret_cast<const void*>(cluster16_kernel);
    auto status=cudaFuncSetAttribute(wide,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(status!=cudaSuccess)return status;
    for(const void* kernel:{wide,reinterpret_cast<const void*>(cluster8_kernel)}){
        status=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,int(kClusterSmem));if(status!=cudaSuccess)return status;
    }
    cudaFuncAttributes attributes{};
    for(const void* kernel:{wide,reinterpret_cast<const void*>(cluster8_kernel),reinterpret_cast<const void*>(window_kernel)}){
        status=cudaFuncGetAttributes(&attributes,kernel);if(status!=cudaSuccess)return status;
    }
    return cudaSuccess;
}
cudaError_t glm53_dsa_topk_sglang(float* scores,int64_t stride,const int32_t* lengths,const int32_t* starts,
        const int32_t* zero_offsets,int32_t* indices,uint32_t rows,uint32_t width,cudaStream_t stream){
    // TopKKernel::launch: few long rows that start at column 0 share each row among a cluster of blocks.
    // More rows than the clusters of one wave take one block each, which is as fast there and needs no plan.
    const uint32_t floor=TopKKernel<false>::get_static_cluster_floor(rows);
    if(!starts&&width>floor&&rows<=kNumPersistentClusters){
        TopKPagedParams params{};
        params.scores=scores;params.seq_lens=lengths;params.page_indices=indices;params.score_stride=stride;params.topk=kTop;
        params.page_bits=6;params.static_cluster_floor=floor;params.batch_size=rows;params.out_stride=kTop;params.out_cols=kTop;
        return rows<=kMaxCluster16BatchSize?launch(cluster16_kernel,dim3(rows,16),16,kClusterSmem,stream,params)
            :launch(cluster8_kernel,dim3(rows,8),8,kClusterSmem,stream,params);
    }
    const TopKRaggedParams params{scores,lengths,starts,zero_offsets,indices,stride,kTop};
    return launch(window_kernel,dim3(rows),0,0,stream,params);
}
