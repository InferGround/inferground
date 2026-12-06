// S1 W-D: minimal torch shim -- c10 ScalarType.
//
// The DeepGEMM host launcher uses a small, closed subset of torch types: a
// tensor handle carrying (data pointer, dtype, sizes, strides) and a dtype
// enum. This shim provides exactly that subset so the W-D C ABI can compile
// DeepGEMM launcher headers without linking libtorch, let alone running a
// Python interpreter.
//
// English-only code (gate: scripts/check-code-english.sh).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace c10 {

enum class ScalarType : int8_t {
    Byte = 0,
    Char = 1,
    Short = 2,
    Int = 3,
    Long = 4,
    Half = 5,
    Float = 6,
    Double = 7,
    Bool = 11,
    BFloat16 = 12,
    Float8_e4m3fn = 13,
    Float8_e5m2 = 14,
    Float4_e2m1fn_x2 = 15,
};

inline constexpr std::size_t elementSize(const ScalarType& t) {
    switch (t) {
        case ScalarType::Byte:             return 1;
        case ScalarType::Char:             return 1;
        case ScalarType::Short:            return 2;
        case ScalarType::Int:              return 4;
        case ScalarType::Long:             return 8;
        case ScalarType::Half:             return 2;
        case ScalarType::Float:            return 4;
        case ScalarType::Double:           return 8;
        case ScalarType::Bool:             return 1;
        case ScalarType::BFloat16:         return 2;
        case ScalarType::Float8_e4m3fn:    return 1;
        case ScalarType::Float8_e5m2:      return 1;
        case ScalarType::Float4_e2m1fn_x2: return 1;
    }
    return 0;
}

inline std::string toString(const ScalarType& t) {
    switch (t) {
        case ScalarType::Byte:             return "uint8";
        case ScalarType::Char:             return "int8";
        case ScalarType::Short:            return "int16";
        case ScalarType::Int:              return "int32";
        case ScalarType::Long:             return "int64";
        case ScalarType::Half:             return "float16";
        case ScalarType::Float:            return "float32";
        case ScalarType::Double:           return "float64";
        case ScalarType::Bool:             return "bool";
        case ScalarType::BFloat16:         return "bfloat16";
        case ScalarType::Float8_e4m3fn:    return "float8_e4m3fn";
        case ScalarType::Float8_e5m2:      return "float8_e5m2";
        case ScalarType::Float4_e2m1fn_x2: return "float4_e2m1fn_x2";
    }
    return "unknown";
}

inline constexpr ScalarType kByte             = ScalarType::Byte;
inline constexpr ScalarType kChar             = ScalarType::Char;
inline constexpr ScalarType kInt              = ScalarType::Int;
inline constexpr ScalarType kFloat            = ScalarType::Float;
inline constexpr ScalarType kBFloat16         = ScalarType::BFloat16;
inline constexpr ScalarType kFloat8_e4m3fn    = ScalarType::Float8_e4m3fn;
inline constexpr ScalarType kFloat8_e5m2      = ScalarType::Float8_e5m2;
inline constexpr ScalarType kFloat4_e2m1fn_x2 = ScalarType::Float4_e2m1fn_x2;
// torch::kInt8 is at::kChar == ScalarType::Char (one byte, signed); DeepGEMM
// uses it as the packed-FP4 container dtype (`kPackedFP4`).
inline constexpr ScalarType kInt8             = ScalarType::Char;

}  // namespace c10
