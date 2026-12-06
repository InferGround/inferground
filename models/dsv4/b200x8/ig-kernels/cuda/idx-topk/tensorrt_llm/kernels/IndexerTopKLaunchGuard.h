/* ig-idx-topk launch-budget guard (K2-1 wide-k): ig-side extension, NOT part
 * of the vendored upstream TensorRT-LLM files.
 *
 * Rationale: the multi-block
 * split+merge dispatch sizes dynamic shared memory linearly in topK
 * (part1: 2*topK*4, merge: topK*4) while the cub BlockRadixSort temp storage
 * sits in each instance's static shared memory, and the code never opts in via
 * cudaFuncSetAttribute. When the static+dynamic total exceeds the device
 * default per-block budget the driver rejects the launch with
 * cudaErrorInvalidValue; the release sync_check_cuda_error is a no-op, so the
 * caller used to see a "successful" launch over an unwritten output buffer.
 * The queries below read the real per-instance attributes and the real device
 * attributes at runtime, so they are arch / cub-version agnostic and never
 * hard-code 48KB or 2048.
 */
#pragma once

#include "tensorrt_llm/common/config.h"
#include <cstddef>

TRTLLM_NAMESPACE_BEGIN

namespace kernels
{

struct IndexerTopKDecodeLaunchBudget
{
    int blocksPerRow = 0;
    int fits = 0;
    // Device default / opt-in shared memory per block (bytes).
    std::size_t defaultSharedPerBlock = 0;
    std::size_t optinSharedPerBlock = 0;
    // Single-block instance (topKPerRowDecode<512, useRadixSort>).
    std::size_t singleStatic = 0;
    std::size_t singleDynamic = 0;
    int singleMaxDynamic = 0;
    int singleFits = 0;
    // Multi-block split instance (topKPerRowDecode<512, true, true>).
    std::size_t splitStatic = 0;
    std::size_t splitDynamic = 0;
    int splitMaxDynamic = 0;
    int splitFits = 0;
    // Multi-block merge instance (topKPerRowDecode<1024, true, false, true>).
    std::size_t mergeStatic = 0;
    std::size_t mergeDynamic = 0;
    int mergeMaxDynamic = 0;
    int mergeFits = 0;
};

/// Fill p out with the launch-budget facts for (numRows, numColumns, topK)
/// under the same blocks-per-row dispatch invokeIndexerTopKDecode will use.
void indexerTopKDecodeLaunchBudgetQuery(int numRows, int numColumns, int topK, int splitWorkThreshold,
    IndexerTopKDecodeLaunchBudget* out);

/// 1 when every kernel instance that the dispatch for (numRows, numColumns,
/// topK) would launch fits the device default shared-memory budget without
/// opt-in; 0 when the caller must refuse and fall back to a host selector.
int indexerTopKDecodeLaunchFits(int numRows, int numColumns, int topK, int splitWorkThreshold = 0);

/// Error-visibility gate for the silent-cuda-error amplifier: deliberately
/// attempt the merge-instance launch with a dynamic shared-memory request above
/// the device opt-in ceiling. Returns 1 when the driver rejects it and
/// cudaGetLastError() reports the error (visibility works), 0 otherwise.
int indexerTopKDecodeErrorVisibilityProbe();

} // namespace kernels

TRTLLM_NAMESPACE_END
