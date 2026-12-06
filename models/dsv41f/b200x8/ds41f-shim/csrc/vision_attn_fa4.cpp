// vision_attn_fa4.cpp - loader and entry for the vision tower's FA4 attention
// (d41f_abi_vision_attn_fa4.h).
//
// The FA4 kernels live in libd41f_fa4.so, which is never part of this tree: it is a
// licensed prebuilt package or generated on the user's machine (ds41f-shim/fa4). The
// loader opens it once, from DS41F_FA4_LIB (serve exports the installed copy's path),
// checks its ABI version and resolves three symbols. Without the variable, with
// DS41F_FA4=0, or when anything fails, d41f_vision_attn_fa4_status says so and the
// tower keeps the built-in entry (d41f_vision_attn_varlen). Once loaded, a failing call
// is an error, not a silent switch: the numerics of the two paths differ.
//
// The arguments are validated by the built-in entry's own gate
// (d41f_int_vision_attn_validate, production knobs), so both paths accept exactly the
// same calls; this file only maps the validated plan onto d41f_fa4_args.

#include "d41f_abi_vision_attn_fa4.h"
#include "d41f_internal.h"

#include <dlfcn.h>

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace {

struct Fa4Library {
    int32_t status = 0;  // 1 loaded, 0 not configured, -1 unusable
    std::string detail;  // path when loaded, reason otherwise
    void *handle = nullptr;
    d41f_fa4_variant_fn variant = nullptr;
    d41f_fa4_varlen_fwd_fn fwd = nullptr;
};

std::string printf_string(const char *format, ...) {
    char buffer[512];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    return buffer;
}

Fa4Library load() {
    Fa4Library lib;
    const char *off = std::getenv("DS41F_FA4");
    if (off != nullptr && std::strcmp(off, "0") == 0) {
        lib.detail = "DS41F_FA4=0";
        return lib;
    }
    const char *path = std::getenv("DS41F_FA4_LIB");
    if (path == nullptr || path[0] == '\0') {
        lib.detail = "DS41F_FA4_LIB unset";
        return lib;
    }
    lib.status = -1;
    // RTLD_LOCAL: the library's CuTe DSL runtime and TVM-FFI stay out of the global
    // symbol namespace the engine's own libraries resolve against.
    lib.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (lib.handle == nullptr) {
        const char *why = dlerror();
        lib.detail = printf_string("dlopen %s: %s", path, why ? why : "unknown error");
        return lib;
    }
    auto version = reinterpret_cast<d41f_fa4_abi_version_fn>(dlsym(lib.handle, "d41f_fa4_abi_version"));
    lib.variant = reinterpret_cast<d41f_fa4_variant_fn>(dlsym(lib.handle, "d41f_fa4_variant"));
    lib.fwd = reinterpret_cast<d41f_fa4_varlen_fwd_fn>(dlsym(lib.handle, "d41f_fa4_varlen_fwd"));
    if (version == nullptr || lib.variant == nullptr || lib.fwd == nullptr) {
        lib.detail = printf_string("%s lacks d41f_fa4_abi_version / d41f_fa4_variant / d41f_fa4_varlen_fwd", path);
        return lib;
    }
    if (version() != D41F_FA4_ABI_VERSION) {
        lib.detail = printf_string("%s reports ABI %d, this build expects %d", path, version(), D41F_FA4_ABI_VERSION);
        return lib;
    }
    lib.status = 1;
    lib.detail = path;
    return lib;
}

const Fa4Library &library() {
    static std::once_flag once;
    static Fa4Library lib;
    std::call_once(once, [] { lib = load(); });
    return lib;
}

int32_t fail(int32_t code, const std::string &message) {
    d41f_internal_set_error(message.c_str());
    return code;
}

}  // namespace

extern "C" int32_t d41f_vision_attn_fa4_status(char *buf, int32_t buf_len) {
    const Fa4Library &lib = library();
    if (buf != nullptr && buf_len > 0) {
        std::snprintf(buf, static_cast<size_t>(buf_len), "%s", lib.detail.c_str());
    }
    return lib.status;
}

extern "C" int32_t d41f_vision_attn_varlen_fa4(const d41f_vision_attn_varlen_args *args, int32_t max_seqlen,
                                               int32_t device, void *stream) {
    const Fa4Library &lib = library();
    if (lib.status != 1) {
        return fail(D41F_ERR_UNSUPPORTED, "d41f_vision_attn_varlen_fa4: FA4 library not loaded (" + lib.detail + ")");
    }
    d41f_vision_attn_plan plan{};
    int32_t rc = d41f_int_vision_attn_validate(args, 0, &plan);
    if (rc != D41F_OK) {
        return rc;
    }
    if (max_seqlen < 1 || static_cast<int64_t>(max_seqlen) > plan.total) {
        return fail(D41F_ERR_INVALID, printf_string("d41f_vision_attn_varlen_fa4: max_seqlen %d outside 1..total (%lld)",
                                                    max_seqlen, static_cast<long long>(plan.total)));
    }
    if (lib.variant(max_seqlen) < 0) {
        return fail(D41F_ERR_UNSUPPORTED, printf_string("d41f_vision_attn_varlen_fa4: no FA4 variant for max_seqlen %d", max_seqlen));
    }
    d41f_fa4_args call{};
    call.q = args->q->data;
    call.k = args->k->data;
    call.v = args->v->data;
    call.out = args->out->data;
    call.cu_seqlens = args->cu_seqlens->data;
    call.total = plan.total;
    call.batch = plan.batch;
    call.q_row_stride = plan.q_row_stride;
    call.k_row_stride = plan.k_row_stride;
    call.v_row_stride = plan.v_row_stride;
    call.out_row_stride = plan.out_row_stride;
    call.num_heads = args->num_heads;
    call.head_dim = args->head_dim;
    call.max_seqlen = max_seqlen;
    call.device = device;
    call.softmax_scale = plan.softmax_scale;
    call.stream = stream;
    char reason[512] = {0};
    rc = lib.fwd(&call, reason, sizeof(reason));
    if (rc != 0) {
        return fail(D41F_ERR_BACKEND, std::string("d41f_vision_attn_varlen_fa4: ") + reason);
    }
    return D41F_OK;
}
