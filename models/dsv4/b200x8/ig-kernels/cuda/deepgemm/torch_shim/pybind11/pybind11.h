// S1 W-D: minimal torch shim -- pybind11 surface touched by DeepGEMM/DeepJIT.
//
// The C ABI never owns a Python interpreter: gil_scoped_release is a no-op
// and the module helpers are only compiled, never called on the GEMM path
// (they back the optional MLOPart locality-domain allocator).
// English-only code (gate: scripts/check-code-english.sh).
#pragma once

#include <cstddef>

// Python C-API probes used by deep_jit/utils/gil.hpp.
inline int Py_IsInitialized() { return 0; }
inline int PyGILState_Check() { return 0; }

namespace pybind11 {

class gil_scoped_release {
public:
    gil_scoped_release() = default;
};

class object {
public:
    template <typename T>
    T cast() const { return T{}; }
    object attr(const char*) const { return {}; }
    template <typename... Args>
    object operator()(Args&&...) const { return {}; }
};

class bytes {
public:
    bytes() = default;
    bytes(const void*, std::size_t) {}
    template <typename T>
    T cast() const { return T{}; }
};

class module_ {
public:
    static module_ import(const char*) { return {}; }
    object attr(const char*) const { return {}; }
    template <typename... Args>
    object operator()(Args&&...) const { return {}; }
};

inline module_ import(const char* name) { return module_::import(name); }

}  // namespace pybind11
