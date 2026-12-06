#include "native-megamoe-weights.h"
#include "native-megamoe-weights-layout.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <limits>

namespace {
using namespace ig_mm_weight;
constexpr int threads = 256;
constexpr uint32_t gate_vectors = gate_w_bytes / sizeof(uint4);
constexpr uint32_t gate_words = gate_sf_bytes / sizeof(uint32_t);
constexpr uint32_t down_words = down_sf_bytes / sizeof(uint32_t);
constexpr uint32_t shared_vectors = 2 * shared_gate_w_bytes / sizeof(uint4);
static_assert(gate_cols_fp4 % sizeof(uint4) == 0 && hidden % sizeof(uint4) == 0);
thread_local char error[384];

int fail(const char* what, cudaError_t code = cudaSuccess) {
    if (code == cudaSuccess) std::snprintf(error, sizeof(error), "%s", what);
    else std::snprintf(error, sizeof(error), "%s: %s", what, cudaGetErrorString(code));
    return 1;
}

template <size_t Count>
bool resident(const ig_mm_weight_buffer (&views)[Count], const uint64_t (&sizes)[Count],
              int device) {
    for (size_t i = 0; i < Count; ++i) {
        const auto address = reinterpret_cast<uintptr_t>(views[i].data);
        const auto extent = views[i].bytes;
        if (!address || address % alignof(uint4) || extent != sizes[i] ||
            extent > std::numeric_limits<uintptr_t>::max() - address)
            return false;
        for (size_t j = 0; j < i; ++j) {
            const auto other = reinterpret_cast<uintptr_t>(views[j].data);
            if (address < other + views[j].bytes && other < address + extent) return false;
        }
        cudaPointerAttributes attr{};
        if (cudaPointerGetAttributes(&attr, views[i].data) != cudaSuccess ||
            attr.type != cudaMemoryTypeDevice || attr.device != device)
            return false;
    }
    return true;
}

bool startup_stream(int device, cudaStream_t stream) {
    int current = -1;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusInvalidated;
    return stream && cudaGetDevice(&current) == cudaSuccess && current == device &&
           cudaStreamIsCapturing(stream, &capture) == cudaSuccess &&
           capture == cudaStreamCaptureStatusNone;
}

__global__ void scan_routed_scales(const uint32_t* gate, const uint32_t* down,
                                       uint32_t* invalid) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr uint32_t total_gate = gate_words * local_experts;
    constexpr uint32_t total_down = down_words * local_experts;
    if ((i < total_gate && has_nan_scale_code(gate[i])) ||
        (i >= total_gate && i < total_gate + total_down && has_nan_scale_code(down[i - total_gate])))
        atomicExch(invalid, 1u);
}

__global__ void routed_expert(int mode, const uint4* gate, const uint32_t* gate_sf,
                              const uint32_t* down_sf, uint4* new_gate,
                              uint32_t* new_gate_sf, uint32_t* new_down_sf) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < gate_vectors) {
        constexpr int vectors_per_row = gate_cols_fp4 / sizeof(uint4);
        const int src = gate_up_source(i / vectors_per_row, intermediate, mode);
        new_gate[i] = gate[src * vectors_per_row + i % vectors_per_row];
    } else if (i < gate_vectors + gate_words) {
        const uint32_t j = i - gate_vectors;
        const int src = gate_up_source(utccp_source(j % gate_rows), intermediate, mode);
        new_gate_sf[j] = gate_sf[j / gate_rows * gate_rows + src];
    } else if (i < gate_vectors + gate_words + down_words) {
        const uint32_t j = i - gate_vectors - gate_words;
        new_down_sf[j] = down_sf[j / down_rows * down_rows + utccp_source(j % down_rows)];
    }
}

__global__ void shared_a8(const uint4* gate, const uint4* up, const uint32_t* gate_sf,
                          const uint32_t* up_sf, const uint32_t* down_sf, uint4* new_gate,
                          uint32_t* new_gate_sf, uint32_t* new_down_sf) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < shared_vectors) {
        constexpr int vectors_per_row = hidden / sizeof(uint4);
        const int src = gate_up_source(i / vectors_per_row, intermediate, w4a8);
        const uint4* plane = src < intermediate ? gate : up;
        new_gate[i] = plane[(src % intermediate) * vectors_per_row + i % vectors_per_row];
    } else if (i < shared_vectors + gate_words) {
        const uint32_t j = i - shared_vectors;
        const int src = gate_up_source(utccp_source(j % gate_rows), intermediate, w4a8);
        const uint32_t* plane = src < intermediate ? gate_sf : up_sf;
        const int packed_k = j / gate_rows;
        const uint32_t word = plane[packed_k / 4 * intermediate + src % intermediate];
        new_gate_sf[j] = repeat_scale_code(word, packed_k % 4);
    } else if (i < shared_vectors + gate_words + down_words) {
        const uint32_t j = i - shared_vectors - gate_words;
        const int packed_k = j / down_rows;
        const uint32_t word = down_sf[packed_k / 4 * down_rows + utccp_source(j % down_rows)];
        new_down_sf[j] = repeat_scale_code(word, packed_k % 4);
    }
}

struct L1Maps {
    uint8_t weight[32];   // destination row in a 32-row window <- source row
    uint8_t scale[128];   // destination word in a 128-word window <- source word
};

// One CTA per 32-row window of one expert: the window is staged through shared memory in
// column chunks, so the permutation is in place and windows never overlap.
__global__ void convert_l1_weights(uint4* gate, L1Maps maps) {
    constexpr int vectors_per_row = gate_cols_fp4 / sizeof(uint4);  // 224
    constexpr int chunk = 56;                                       // vectors per row per pass
    static_assert(vectors_per_row % chunk == 0);
    __shared__ uint4 tile[32][chunk];
    uint4* window = gate + static_cast<uint64_t>(blockIdx.x) * 32 * vectors_per_row;
    for (int base = 0; base < vectors_per_row; base += chunk) {
        for (int i = threadIdx.x; i < 32 * chunk; i += blockDim.x)
            tile[i / chunk][i % chunk] = window[(i / chunk) * vectors_per_row + base + i % chunk];
        __syncthreads();
        for (int i = threadIdx.x; i < 32 * chunk; i += blockDim.x)
            window[(i / chunk) * vectors_per_row + base + i % chunk] = tile[maps.weight[i / chunk]][i % chunk];
        __syncthreads();
    }
}

// One CTA per (expert, packed-K plane): 6144 MN-major words, 48 windows of 128.
__global__ void convert_l1_scales(uint32_t* gate_sf, L1Maps maps) {
    __shared__ uint32_t plane[gate_rows];
    uint32_t* words = gate_sf + static_cast<uint64_t>(blockIdx.x) * gate_rows;
    for (int i = threadIdx.x; i < gate_rows; i += blockDim.x) plane[i] = words[i];
    __syncthreads();
    for (int i = threadIdx.x; i < gate_rows; i += blockDim.x)
        words[i] = plane[i - i % 128 + maps.scale[i % 128]];
}

__global__ void unpack_shared_gate_up(const uint4* packed, uint4* out) {
    constexpr uint32_t vectors_per_row = hidden / sizeof(uint4);
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < gate_rows * vectors_per_row) {
        const int row = i / vectors_per_row;
        out[gate_up_source(row, intermediate, w4a8) * vectors_per_row + i % vectors_per_row] = packed[i];
    }
}

// Host-side maps from the same layout functions as the cold repack.
bool l1_maps(int to_mode, L1Maps* maps) {
    const int from_mode = to_mode == w4a4 ? w4a8 : w4a4;
    for (int r = 0; r < 32; ++r) {
        const int canonical = gate_up_source(r, intermediate, to_mode);
        int found = -1;
        for (int p = 0; p < 32; ++p)
            if (gate_up_source(p, intermediate, from_mode) == canonical) found = p;
        if (found < 0) return false;
        maps->weight[r] = static_cast<uint8_t>(found);
    }
    for (int j = 0; j < 128; ++j) {
        const int canonical = gate_up_source(utccp_source(j), intermediate, to_mode);
        int found = -1;
        for (int q = 0; q < 128; ++q)
            if (gate_up_source(utccp_source(q), intermediate, from_mode) == canonical) found = q;
        if (found < 0) return false;
        maps->scale[j] = static_cast<uint8_t>(found);
    }
    return true;
}

bool runtime_stream(int device, cudaStream_t stream) {
    int current = -1;
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusInvalidated;
    return stream && cudaGetDevice(&current) == cudaSuccess && current == device &&
           cudaStreamIsCapturing(stream, &capture) == cudaSuccess &&
           capture == cudaStreamCaptureStatusNone;
}

int finish(cudaStream_t stream, cudaError_t status, const char* what) {
    const auto completed = cudaStreamSynchronize(stream);
    const auto failure = status != cudaSuccess ? status : completed;
    return failure == cudaSuccess ? 0 : fail(what, failure);
}
}  // namespace

extern "C" const char* ds_mm_weight_last_error(void) { return error; }

extern "C" uint64_t ds_mm_routed_weight_scratch_bytes(void) { return scratch_bytes; }

extern "C" int ds_mm_repack_routed_weights(int32_t mode, int32_t device,
                                           const ig_mm_routed_weight_storage* layer,
                                           ig_mm_weight_buffer scratch, void* cuda_stream) {
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    if (!layer || (mode != w4a8 && mode != w4a4) || !startup_stream(device, stream))
        return fail("Invalid native MegaMoE routed layout or startup stream");
    const ig_mm_weight_buffer views[]{layer->gate_up, layer->gate_up_scale,
                                      layer->down, layer->down_scale, scratch};
    const uint64_t sizes[]{gate_w_bytes * local_experts, gate_sf_bytes * local_experts,
                           down_w_bytes * local_experts, down_sf_bytes * local_experts,
                           scratch_bytes};
    if (!resident(views, sizes, device)) return fail("Invalid resident routed weights or scratch");
    auto* temp = static_cast<uint8_t*>(scratch.data);
    auto* new_gate = reinterpret_cast<uint4*>(temp);
    auto* new_gate_sf = reinterpret_cast<uint32_t*>(temp + gate_w_bytes);
    auto* new_down_sf = reinterpret_cast<uint32_t*>(temp + gate_w_bytes + gate_sf_bytes);

    // Preserve the native loader's nonfinite-scale admission without reading
    // any weight payload back to the CPU. The scratch flag is reused below.
    auto* invalid = reinterpret_cast<uint32_t*>(temp);
    auto status = cudaMemsetAsync(invalid, 0, sizeof(*invalid), stream);
    uint32_t rejected = 0;
    if (status == cudaSuccess) {
        constexpr int scan_blocks = ((gate_words + down_words) * local_experts + threads - 1) / threads;
        scan_routed_scales<<<scan_blocks, threads, 0, stream>>>(
            static_cast<const uint32_t*>(layer->gate_up_scale.data),
            static_cast<const uint32_t*>(layer->down_scale.data), invalid);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(&rejected, invalid, sizeof(rejected), cudaMemcpyDeviceToHost, stream);
    if (finish(stream, status, "Validate native MegaMoE routed scale words")) return 1;
    if (rejected) return fail("Native MegaMoE routed UE8M0 contains a NaN scale");

    constexpr int blocks = (gate_vectors + gate_words + down_words + threads - 1) / threads;
    status = cudaSuccess;
    for (int expert = 0; expert < local_experts && status == cudaSuccess; ++expert) {
        auto* gate = reinterpret_cast<uint4*>(static_cast<uint8_t*>(layer->gate_up.data)
                                             + expert * gate_w_bytes);
        auto* gate_sf = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(layer->gate_up_scale.data)
                                                   + expert * gate_sf_bytes);
        auto* down_sf = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(layer->down_scale.data)
                                                   + expert * down_sf_bytes);
        routed_expert<<<blocks, threads, 0, stream>>>(mode, gate, gate_sf, down_sf,
                                                      new_gate, new_gate_sf, new_down_sf);
        status = cudaGetLastError();
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(gate, new_gate, gate_w_bytes, cudaMemcpyDeviceToDevice, stream);
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(gate_sf, new_gate_sf, gate_sf_bytes, cudaMemcpyDeviceToDevice, stream);
        if (status == cudaSuccess)
            status = cudaMemcpyAsync(down_sf, new_down_sf, down_sf_bytes, cudaMemcpyDeviceToDevice, stream);
    }
    return finish(stream, status, "Repack native MegaMoE routed weights");
}

extern "C" int ds_mm_pack_shared_a8_weights(int32_t device, const ig_mm_shared_a8_source* input,
                                            const ig_mm_shared_a8_destination* output,
                                            void* cuda_stream) {
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    if (!input || !output || !startup_stream(device, stream))
        return fail("Invalid native MegaMoE shared layout or startup stream");
    const ig_mm_weight_buffer views[]{input->gate, input->gate_scale, input->up, input->up_scale,
        input->down_scale, output->gate_up, output->gate_up_scale, output->down_scale};
    const uint64_t sizes[]{shared_gate_w_bytes, shared_gate_sf_bytes, shared_gate_w_bytes,
        shared_gate_sf_bytes, shared_down_sf_bytes, 2 * shared_gate_w_bytes, gate_sf_bytes, down_sf_bytes};
    if (!resident(views, sizes, device)) return fail("Invalid resident shared FP8 weights or scales");
    constexpr int blocks = (shared_vectors + gate_words + down_words + threads - 1) / threads;
    shared_a8<<<blocks, threads, 0, stream>>>(
        static_cast<const uint4*>(input->gate.data), static_cast<const uint4*>(input->up.data),
        static_cast<const uint32_t*>(input->gate_scale.data),
        static_cast<const uint32_t*>(input->up_scale.data),
        static_cast<const uint32_t*>(input->down_scale.data), static_cast<uint4*>(output->gate_up.data),
        static_cast<uint32_t*>(output->gate_up_scale.data), static_cast<uint32_t*>(output->down_scale.data));
    return finish(stream, cudaGetLastError(), "Pack native W4A8 shared FP8 weights");
}

extern "C" int ds_mm_convert_routed_l1(int32_t to_mode, int32_t device,
                                       const ig_mm_routed_weight_storage* layer, void* cuda_stream) {
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    L1Maps maps{};
    if (!layer || (to_mode != w4a8 && to_mode != w4a4) || !runtime_stream(device, stream) || !l1_maps(to_mode, &maps))
        return fail("Invalid native MegaMoE layout conversion or stream");
    const ig_mm_weight_buffer views[]{layer->gate_up, layer->gate_up_scale};
    const uint64_t sizes[]{gate_w_bytes * local_experts, gate_sf_bytes * local_experts};
    if (!resident(views, sizes, device)) return fail("Invalid resident routed gate/up weights");
    convert_l1_weights<<<local_experts * gate_rows / 32, threads, 0, stream>>>(
        static_cast<uint4*>(layer->gate_up.data), maps);
    auto status = cudaGetLastError();
    if (status == cudaSuccess) {
        convert_l1_scales<<<local_experts * gate_pack, threads, 0, stream>>>(
            static_cast<uint32_t*>(layer->gate_up_scale.data), maps);
        status = cudaGetLastError();
    }
    return status == cudaSuccess ? 0 : fail("Launch native MegaMoE layout conversion", status);
}

extern "C" int ds_mm_unpack_shared_gate_up(int32_t device, ig_mm_weight_buffer packed,
                                           ig_mm_weight_buffer out, void* cuda_stream) {
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    const ig_mm_weight_buffer views[]{packed, out};
    const uint64_t sizes[]{2 * shared_gate_w_bytes, 2 * shared_gate_w_bytes};
    if (!runtime_stream(device, stream) || !resident(views, sizes, device))
        return fail("Invalid shared gate/up unpack buffers or stream");
    constexpr uint32_t vectors = 2 * shared_gate_w_bytes / sizeof(uint4);
    unpack_shared_gate_up<<<(vectors + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const uint4*>(packed.data), static_cast<uint4*>(out.data));
    const auto status = cudaGetLastError();
    return status == cudaSuccess ? 0 : fail("Launch shared gate/up unpack", status);
}
