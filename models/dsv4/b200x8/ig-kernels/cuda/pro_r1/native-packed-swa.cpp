#include "native-packed-swa.h"

#include <tvm/ffi/c_api.h>
#include <tvm/ffi/extra/c_env_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <dlfcn.h>
#include <limits>
#include <new>

struct Module {
    void* library;
    TVMFFISafeCallType invoke;
};

struct ig_pro_packed_swa {
    Module module;
};

struct ig_pro_packed_extra {
    Module module;
    int64_t page_slots;
};

struct ig_pro_packed_query {
    Module module;
};

namespace {
constexpr int64_t head = 512;
constexpr int64_t rope = 64;
constexpr int64_t slots_per_page = 256;
constexpr int64_t data_per_slot = 576;
constexpr int64_t bytes_per_slot = 584;
constexpr int64_t page_bytes =
    ((slots_per_page * bytes_per_slot + data_per_slot - 1) / data_per_slot) * data_per_slot;
static_assert(page_bytes == 149760);

thread_local char error[512];

int fail(const char* message) {
    std::snprintf(error, sizeof(error), "%s", message);
    return 1;
}

void take_ffi_error(const char* fallback) {
    TVMFFIObjectHandle raised = nullptr;
    TVMFFIErrorMoveFromRaised(&raised);
    if (!raised) {
        fail(fallback);
        return;
    }
    const auto message = TVMFFIErrorGetCellPtr(raised)->message;
    std::snprintf(error, sizeof(error), "%.*s",
                  static_cast<int>(std::min(message.size, sizeof(error) - 1)), message.data);
    TVMFFIObjectDecRef(raised);
}

bool covers(ig_pro_swa_buffer buffer, int64_t rows, int64_t stride,
            int64_t width, uint64_t element_bytes, uint64_t alignment) {
    if (!buffer.data || reinterpret_cast<uintptr_t>(buffer.data) % alignment != 0 ||
        rows <= 0 || stride < width || width <= 0) return false;
    const auto count = static_cast<uint64_t>(rows - 1);
    const auto row_stride = static_cast<uint64_t>(stride);
    const auto row_width = static_cast<uint64_t>(width);
    const auto max_elements = buffer.bytes / element_bytes;
    if (max_elements < row_width || count > (max_elements - row_width) / row_stride)
        return false;
    return buffer.bytes <= std::numeric_limits<uintptr_t>::max() -
                               reinterpret_cast<uintptr_t>(buffer.data);
}

bool overlaps(ig_pro_swa_buffer left, ig_pro_swa_buffer right) {
    const auto a = reinterpret_cast<uintptr_t>(left.data);
    const auto b = reinterpret_cast<uintptr_t>(right.data);
    return a < b + right.bytes && b < a + left.bytes;
}

DLTensor borrow(ig_pro_swa_buffer buffer, int32_t device, int32_t ndim, DLDataType type,
                std::array<int64_t, 2>& shape, std::array<int64_t, 2>& strides) {
    return DLTensor{buffer.data, DLDevice{kDLCUDA, device}, ndim, type, shape.data(),
                    strides.data(), 0};
}
int load_module(const char* path, const char* symbol, Module& module) {
    if (!path || !*path) return fail("Missing pinned packed KV JIT module");
    void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
    if (!library) return fail(dlerror());
    auto invoke = reinterpret_cast<TVMFFISafeCallType>(dlsym(library, symbol));
    if (!invoke) {
        const int rc = fail(dlerror());
        dlclose(library);
        return rc;
    }
    module = Module{library, invoke};
    return 0;
}

int launch_module(Module module, TVMFFIAny* args, int32_t count, int32_t device, void* stream) {
    TVMFFIStreamHandle prior = nullptr;
    if (TVMFFIEnvSetStream(kDLCUDA, device, stream, &prior)) {
        take_ffi_error("Set packed KV writer stream");
        return 1;
    }
    TVMFFIAny result{};
    const int rc = module.invoke(nullptr, args, count, &result);
    if (rc) take_ffi_error("Launch pinned packed KV writer");
    const int restored = TVMFFIEnvSetStream(kDLCUDA, device, prior, nullptr);
    if (restored && !rc) take_ffi_error("Restore packed KV writer stream");
    if (rc || restored) return 1;
    if (result.type_index != kTVMFFINone) {
        if (result.type_index >= kTVMFFIStaticObjectBegin) TVMFFIObjectDecRef(result.v_obj);
        return fail("Pinned packed KV writer must return no values");
    }
    return 0;
}

}  // namespace

extern "C" const char* ds_pro_packed_swa_last_error() { return error; }

extern "C" int ds_pro_packed_swa_open(const char* path, ig_pro_packed_swa** out) {
    if (!out) return fail("Missing packed SWA module output");
    *out = nullptr;
    Module module{};
    if (load_module(path, "__tvm_ffi_forward", module)) return 1;
    *out = new (std::nothrow) ig_pro_packed_swa{module};
    if (*out) return 0;
    dlclose(module.library);
    return fail("Unable to allocate packed SWA module state");
}

extern "C" int ds_pro_packed_swa_launch(ig_pro_packed_swa* writer, const ig_pro_swa_write* write,
                                        int32_t device, void* stream, float epsilon) {
    if (!writer || !write || device < 0 || !stream || !std::isfinite(epsilon) || epsilon <= 0.0f)
        return fail("Invalid packed SWA writer, stream, or epsilon");
    const auto& w = *write;
    if (w.rows < 0 || w.rows > std::numeric_limits<int32_t>::max() ||
        w.rotary_rows <= 0 || w.page_count <= 0 ||
        w.page_count > (static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1) /
                           slots_per_page)
        return fail("Invalid packed SWA row or page count");
    if (w.rows == 0) return 0;

    if (w.projection_row_stride % 2 != 0 ||
        !covers(w.projection_bf16, w.rows, w.projection_row_stride, head, 2, 4) ||
        !covers(w.norm_weight_bf16, 1, head, head, 2, 4) ||
        !covers(w.rotary_f32, w.rotary_rows, rope, rope, 4, 8) ||
        !covers(w.positions_i64, 1, w.rows, w.rows, 8, 8) ||
        !covers(w.write_slots_i32, 1, w.rows, w.rows, 4, 4) ||
        !covers(w.pages_u8, w.page_count, page_bytes, page_bytes, 1, 16))
        return fail("Invalid packed SWA tensor extent, stride, or alignment");
    for (const auto input : {w.projection_bf16, w.norm_weight_bf16, w.rotary_f32,
                             w.positions_i64, w.write_slots_i32}) {
        if (overlaps(input, w.pages_u8))
            return fail("Packed SWA pages overlap an input");
    }

    std::array<std::array<int64_t, 2>, 6> shape{{
        {w.rows, head}, {head, 0}, {w.rotary_rows, rope}, {w.rows, 0},
        {w.rows, 0}, {w.page_count, page_bytes},
    }};
    std::array<std::array<int64_t, 2>, 6> strides{{
        {w.projection_row_stride, 1}, {1, 0}, {rope, 1}, {1, 0},
        {1, 0}, {page_bytes, 1},
    }};
    constexpr DLDataType bf16{kDLBfloat, 16, 1};
    constexpr DLDataType f32{kDLFloat, 32, 1};
    constexpr DLDataType i64{kDLInt, 64, 1};
    constexpr DLDataType i32{kDLInt, 32, 1};
    constexpr DLDataType u8{kDLUInt, 8, 1};
    DLTensor tensors[]{
        borrow(w.projection_bf16, device, 2, bf16, shape[0], strides[0]),
        borrow(w.norm_weight_bf16, device, 1, bf16, shape[1], strides[1]),
        borrow(w.rotary_f32, device, 2, f32, shape[2], strides[2]),
        borrow(w.positions_i64, device, 1, i64, shape[3], strides[3]),
        borrow(w.write_slots_i32, device, 1, i32, shape[4], strides[4]),
        borrow(w.pages_u8, device, 2, u8, shape[5], strides[5]),
    };
    TVMFFIAny args[7]{};
    for (unsigned i = 0; i < 6; ++i) {
        args[i].type_index = kTVMFFIDLTensorPtr;
        args[i].v_ptr = &tensors[i];
    }
    args[6].type_index = kTVMFFIFloat;
    args[6].v_float64 = epsilon;
    return launch_module(writer->module, args, 7, device, stream);
}

extern "C" void ds_pro_packed_swa_close(ig_pro_packed_swa* writer) {
    if (!writer) return;
    dlclose(writer->module.library);
    delete writer;
}


extern "C" int ds_pro_packed_query_open(const char* path, ig_pro_packed_query** out) {
    if (!out) return fail("Missing packed query module output");
    *out = nullptr;
    Module module{};
    if (load_module(path, "__tvm_ffi_forward", module)) return 1;
    *out = new (std::nothrow) ig_pro_packed_query{module};
    if (*out) return 0;
    dlclose(module.library);
    return fail("Unable to allocate packed query module state");
}

static int packed_query(int64_t rows, ig_pro_packed_query* query, const ig_pro_m8192_query* tensors,
                                          int32_t device, void* stream, float epsilon) {
    constexpr int64_t heads = 128;
    constexpr int64_t stride = heads * head;
    if (!query || !tensors || !stream || device < 0 || !std::isfinite(epsilon) || epsilon <= 0.0f)
        return fail("Invalid packed query module, stream, or epsilon");
    const auto& q = *tensors;
    if (q.rotary_rows < rows || q.rotary_rows > std::numeric_limits<int32_t>::max() ||
        q.input_bf16.bytes != static_cast<uint64_t>(rows) * stride * 2 ||
        q.output_bf16.bytes != static_cast<uint64_t>(rows) * stride * 2 ||
        q.rotary_f32.bytes != static_cast<uint64_t>(q.rotary_rows) * rope * 4 ||
        q.positions_i64.bytes != static_cast<uint64_t>(rows) * 8 ||
        !covers(q.input_bf16, rows, stride, stride, 2, 16) ||
        !covers(q.output_bf16, rows, stride, stride, 2, 16) ||
        !covers(q.rotary_f32, q.rotary_rows, rope, rope, 4, 8) ||
        !covers(q.positions_i64, 1, rows, rows, 8, 8))
        return fail("Packed Pro query geometry or alignment differs");
    for (const auto input : {q.input_bf16, q.rotary_f32, q.positions_i64}) {
        if (overlaps(input, q.output_bf16)) return fail("Packed Pro query output overlaps input");
    }

    std::array<int64_t, 3> query_shape{rows, heads, head};
    std::array<int64_t, 3> query_stride{stride, head, 1};
    std::array<int64_t, 2> rotary_shape{q.rotary_rows, rope};
    std::array<int64_t, 2> rotary_stride{rope, 1};
    std::array<int64_t, 2> position_shape{rows, 0};
    std::array<int64_t, 2> position_stride{1, 0};
    const DLDevice cuda{kDLCUDA, device};
    constexpr DLDataType bf16{kDLBfloat, 16, 1};
    DLTensor args_tensors[]{
        {q.input_bf16.data, cuda, 3, bf16, query_shape.data(), query_stride.data(), 0},
        {q.output_bf16.data, cuda, 3, bf16, query_shape.data(), query_stride.data(), 0},
        borrow(q.rotary_f32, device, 2, {kDLFloat, 32, 1}, rotary_shape, rotary_stride),
        borrow(q.positions_i64, device, 1, {kDLInt, 64, 1}, position_shape, position_stride),
    };
    TVMFFIAny args[5]{};
    for (unsigned i = 0; i < 4; ++i) {
        args[i].type_index = kTVMFFIDLTensorPtr;
        args[i].v_ptr = &args_tensors[i];
    }
    args[4].type_index = kTVMFFIFloat;
    args[4].v_float64 = epsilon;
    return launch_module(query->module, args, 5, device, stream);
}

static int packed_inverse_rope(int64_t rows, ig_pro_packed_query* module,
    const ig_pro_m8192_inverse_rope* tensors, int32_t device, void* stream) {
    constexpr int64_t heads = 128;
    constexpr int64_t stride = heads * head;
    if (!module || !tensors || !stream || device < 0) return fail("Invalid full inverse RoPE module");
    const auto& view = *tensors;
    if (view.rotary_rows < rows || view.rotary_rows > std::numeric_limits<int32_t>::max()
        || view.attended_bf16.bytes != static_cast<uint64_t>(rows) * stride * 2
        || view.rotary_f32.bytes != static_cast<uint64_t>(view.rotary_rows) * rope * 4
        || view.positions_i64.bytes != static_cast<uint64_t>(rows) * 8
        || !covers(view.attended_bf16, rows, stride, stride, 2, 16)
        || !covers(view.rotary_f32, view.rotary_rows, rope, rope, 4, 8)
        || !covers(view.positions_i64, 1, rows, rows, 8, 8)
        || overlaps(view.attended_bf16, view.rotary_f32)
        || overlaps(view.attended_bf16, view.positions_i64))
        return fail("Packed Pro inverse RoPE geometry differs");

    std::array<int64_t, 3> q_shape{rows, heads, rope};
    std::array<int64_t, 3> q_stride{stride, head, 1};
    std::array<int64_t, 2> rotary_shape{view.rotary_rows, rope};
    std::array<int64_t, 2> rotary_stride{rope, 1};
    std::array<int64_t, 2> position_shape{rows, 0};
    std::array<int64_t, 2> position_stride{1, 0};
    const DLDevice cuda{kDLCUDA, device};
    constexpr DLDataType bf16{kDLBfloat, 16, 1};
    auto* tail = static_cast<uint8_t*>(view.attended_bf16.data) + (head - rope) * 2;
    DLTensor args_tensors[]{
        {tail, cuda, 3, bf16, q_shape.data(), q_stride.data(), 0},
        borrow(view.rotary_f32, device, 2, {kDLFloat, 32, 1}, rotary_shape, rotary_stride),
        borrow(view.positions_i64, device, 1, {kDLInt, 64, 1}, position_shape, position_stride),
    };
    TVMFFIAny args[5]{};
    args[0].type_index = args[2].type_index = args[3].type_index = kTVMFFIDLTensorPtr;
    args[0].v_ptr = &args_tensors[0];
    args[1].type_index = kTVMFFINone;
    args[2].v_ptr = &args_tensors[1];
    args[3].v_ptr = &args_tensors[2];
    args[4].type_index = kTVMFFIBool;
    args[4].v_int64 = 1;
    return launch_module(module->module, args, 5, device, stream);
}


extern "C" int ds_pro_packed_query_m8192(ig_pro_packed_query* query,
    const ig_pro_m8192_query* view, int32_t device, void* stream, float epsilon) {
    return packed_query(8192, query, view, device, stream, epsilon);
}

extern "C" int ds_pro_packed_query_b32(ig_pro_packed_query* query,
    const ig_pro_m8192_query* view, int32_t device, void* stream, float epsilon) {
    return ds_pro_packed_query_decode_rows(32, query, view, device, stream, epsilon);
}

extern "C" int ds_pro_packed_query_decode_rows(uint32_t rows, ig_pro_packed_query* query,
    const ig_pro_m8192_query* view, int32_t device, void* stream, float epsilon) {
    if (rows < 1 || rows > 128) return fail("Invalid packed query decode row count");
    return packed_query(rows, query, view, device, stream, epsilon);
}

extern "C" int ds_pro_packed_inverse_rope_m8192(ig_pro_packed_query* query,
    const ig_pro_m8192_inverse_rope* view, int32_t device, void* stream) {
    return packed_inverse_rope(8192, query, view, device, stream);
}

extern "C" int ds_pro_packed_inverse_rope_b32(ig_pro_packed_query* query,
    const ig_pro_m8192_inverse_rope* view, int32_t device, void* stream) {
    return ds_pro_packed_inverse_rope_decode_rows(32, query, view, device, stream);
}

extern "C" int ds_pro_packed_inverse_rope_decode_rows(uint32_t rows, ig_pro_packed_query* query,
    const ig_pro_m8192_inverse_rope* view, int32_t device, void* stream) {
    if (rows < 1 || rows > 128) return fail("Invalid packed inverse RoPE decode row count");
    return packed_inverse_rope(rows, query, view, device, stream);
}

extern "C" void ds_pro_packed_query_close(ig_pro_packed_query* query) {
    if (!query) return;
    dlclose(query->module.library);
    delete query;
}

extern "C" int ds_pro_packed_extra_open(const char* path, int32_t ratio, ig_pro_packed_extra** out) {
    if (!out) return fail("Missing packed compressed KV module output");
    *out = nullptr;
    if (ratio != 4 && ratio != 128) return fail("Packed extra KV ratio must be C4 or C128");
    Module module{};
    if (load_module(path, "__tvm_ffi_run", module)) return 1;
    *out = new (std::nothrow) ig_pro_packed_extra{module, slots_per_page / ratio};
    if (*out) return 0;
    dlclose(module.library);
    return fail("Unable to allocate packed compressed KV module state");
}

extern "C" int ds_pro_packed_extra_launch(ig_pro_packed_extra* writer,
                                          const ig_pro_extra_write* write,
                                          int32_t device, void* stream) {
    if (!writer || !write || device < 0 || !stream)
        return fail("Invalid packed compressed KV writer or stream");
    const auto& w = *write;
    const auto slots = writer->page_slots;
    const auto stride = ((slots * bytes_per_slot + data_per_slot - 1) / data_per_slot) * data_per_slot;
    if (w.rows < 0 || w.rows > std::numeric_limits<int32_t>::max() ||
        w.page_count <= 0 || w.page_count >
            (static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1) / slots)
        return fail("Invalid packed compressed KV row or page count");
    if (w.rows == 0) return 0;
    if (!covers(w.values_bf16, w.rows, head, head, 2, 4) ||
        !covers(w.write_slots_i32, 1, w.rows, w.rows, 4, 4) ||
        !covers(w.pages_u8, w.page_count, stride, stride, 1, 16) ||
        overlaps(w.values_bf16, w.pages_u8) || overlaps(w.write_slots_i32, w.pages_u8))
        return fail("Invalid packed compressed KV span or alias");
    std::array<int64_t, 2> input_shape{w.rows, head}, input_stride{head, 1};
    std::array<int64_t, 2> pages_shape{w.page_count, stride}, pages_stride{stride, 1};
    std::array<int64_t, 2> slots_shape{w.rows, 0}, slots_stride{1, 0};
    DLTensor tensors[]{
        borrow(w.values_bf16, device, 2, {kDLBfloat, 16, 1}, input_shape, input_stride),
        borrow(w.pages_u8, device, 2, {kDLUInt, 8, 1}, pages_shape, pages_stride),
        borrow(w.write_slots_i32, device, 1, {kDLInt, 32, 1}, slots_shape, slots_stride),
    };
    TVMFFIAny args[3]{};
    for (unsigned i = 0; i < 3; ++i) {
        args[i].type_index = kTVMFFIDLTensorPtr;
        args[i].v_ptr = &tensors[i];
    }
    return launch_module(writer->module, args, 3, device, stream);
}

extern "C" void ds_pro_packed_extra_close(ig_pro_packed_extra* writer) {
    if (!writer) return;
    dlclose(writer->module.library);
    delete writer;
}
