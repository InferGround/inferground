/* ROUTE-E0: effective-JIT-configuration accessor for the DeepGEMM C ABI.
 *
 * Discipline: every JIT/compile call must strongly
 * print its include/library paths and their origin. The A5 device failure was
 * deep_jit::Parser::parse_includes_into_hash reporting an EMPTY path, which is
 * what the parser does whenever the include name is not found under any of its
 * include_dirs; the CPU-only probe ruled out the package tree itself (both the
 * route and the W-D pkg resolve, with the same digest). This accessor therefore
 * reports the configuration the process is ACTUALLY using, not the one we think
 * we passed: DeepJIT Config::to_json(), the env vars that feed it, and the
 * resolved JIT cache directory.
 *
 * It lives in its own translation unit so deep_gemm_cabi.cpp stays
 * byte-identical (that file is sha256-pinned as the untouched default path).
 *
 * English-only code (gate: scripts/check-code-english.sh).
 */
#include "deep_gemm_expert_route.h"

#include "csrc/runtime/jit.hpp"

#include <cstdlib>
#include <string>

namespace {

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (const char c : in) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') { out += "\\n"; }
        else out.push_back(c);
    }
    return out;
}

const char* env_or_empty(const char* key) {
    const char* value = std::getenv(key);
    return value == nullptr ? "" : value;
}

}  // namespace

/* Returns a JSON object describing the effective JIT configuration. The buffer
 * is thread-local and owned by this translation unit; callers must not free it. */
extern "C" const char* dg_jit_info_json(void) {
    static thread_local std::string buffer;
    std::string dirs;
    std::string prefixes;
    std::string root;
    try {
        const auto& config = deep_gemm::jit.get()->config;
        root = config.python_library_root.string();
        for (const auto& dir : config.include_dirs) {
            if (!dirs.empty()) dirs += ",";
            dirs += "\"" + json_escape(dir.string()) + "\"";
        }
        for (const auto& prefix : config.include_prefixes) {
            if (!prefixes.empty()) prefixes += ",";
            prefixes += "\"" + json_escape(prefix) + "\"";
        }
    } catch (const std::exception& e) {
        dirs = "";
        root = std::string("<jit-not-constructed: ") + json_escape(e.what()) + ">";
    }
    buffer = "{\"jit_info\":1,\"python_library_root\":\"" + json_escape(root) +
             "\",\"include_dirs\":[" + dirs + "],\"include_prefixes\":[" + prefixes + "]," +
             "\"env\":{\"DS_GEMM_CACHE\":\"" + json_escape(env_or_empty("DS_GEMM_CACHE")) +
             "\",\"JIT_CACHE_DIR\":\"" + json_escape(env_or_empty("JIT_CACHE_DIR")) +
             "\",\"DG_CABI_PKG\":\"" + json_escape(env_or_empty("DG_CABI_PKG")) + "\"," +
             "\"DS_GEMM_EXPERT_ROUTE\":\"" + json_escape(env_or_empty("DS_GEMM_EXPERT_ROUTE")) + "\"}}";
    return buffer.c_str();
}
