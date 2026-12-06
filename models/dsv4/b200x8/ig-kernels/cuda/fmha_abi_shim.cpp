// fmha_abi_shim.cpp -- ABI shim for the upstream-prebuilt libTrtLlmGen*.a.
//
// WHY THIS FILE EXISTS
// The two archives under cuda/fmha-kernels/lib (libTrtLlmGenFmhaLib.a and
// libTrtLlmGen.a) are upstream-prebuilt objects. They were built against a
// GCC >= 11 libstdc++, so they import two symbols that a GCC <= 10 host
// libstdc++ does not provide:
//
//   std::to_chars(char*, char*, float)   -- the C++17 floating-point overload,
//                                           only in libstdc++ from GCC 11 on.
//   std::__throw_bad_array_new_length()  -- GCC 11+; GCC 9 only has the C
//                                           entry point __cxa_throw_bad_array_new_length.
//
// The archive sources are not in this repository (only headers are, e.g.
// trtllmGen_fmha_export/trtllm/dev/TmemTile.h without TmemTile.cpp), so the
// archives cannot be rebuilt here. This TU supplies the two symbols so a host
// without GCC >= 11 can still link the FMHA path. build.rs compiles it only
// when `host_lacks_shim_symbols()` finds the host libstdc++ missing them, so a
// GCC >= 11 machine keeps the real libstdc++ implementations.
//
// The float overload is also exported as `ig_fmha_shim_to_chars_f32` so the
// Rust side can pin its round-trip behaviour (tests/fmha_abi_shim.rs).

#include <charconv>
#include <cstddef>
#include <cstdio>
#include <new>
#include <system_error>

namespace std {

// GCC 9's <charconv> declares only the integer overloads, so this definition
// provides the float overload the prebuilt objects import. "%.9g" has nine
// significant digits, which round-trips every binary32 value exactly.
to_chars_result to_chars(char* first, char* last, float value) {
    if (first >= last) {
        return to_chars_result{last, std::errc::value_too_large};
    }
    const int n = std::snprintf(first, static_cast<std::size_t>(last - first), "%.9g",
                                static_cast<double>(value));
    if (n < 0 || first + n >= last) {
        return to_chars_result{last, std::errc::value_too_large};
    }
    return to_chars_result{first + n, std::errc{}};
}

}  // namespace std

namespace std {

__attribute__((noreturn)) void __throw_bad_array_new_length() {
    throw std::bad_array_new_length();
}

}  // namespace std

// Test surface for tests/fmha_abi_shim.rs: format `value` into [buf, buf+cap)
// and return the number of bytes written, or -1 when it does not fit.
extern "C" int ig_fmha_shim_to_chars_f32(float value, char* buf, int cap) {
    if (buf == nullptr || cap <= 0) {
        return -1;
    }
    const std::to_chars_result r = std::to_chars(buf, buf + cap, value);
    if (r.ec != std::errc{}) {
        return -1;
    }
    return static_cast<int>(r.ptr - buf);
}
