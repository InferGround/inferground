/* ig-fmha shim: minimal replacement for upstream TRT-LLM logger.h.
 *
 * The fmha-kernels closure uses the printf-style TLLM_LOG_{TRACE,DEBUG,INFO,
 * WARNING,ERROR} macros, and trtllmGenLogCompat.h additionally drives the
 * class interface (Logger::Level, getLogger(), isEnabled(level), log(level,
 * "%s", str)) to bridge the trtllm-gen streaming-style macros. Upstream
 * logger.h (413 lines) carries MPI/TensorRT plugin/Windows machinery none of
 * which can run here; this shim keeps exactly that class surface and macro
 * set with stderr output. Default level WARNING (upstream INFO, lowered here
 * so the engine log is not flooded); override with TLLM_LOG_LEVEL=
 * trace|debug|info|warning|error.
 * Upstream: NVIDIA/TensorRT-LLM main
 * cpp/include/tensorrt_llm/common/logger.h
 */
#pragma once

#include "tensorrt_llm/common/config.h"

#include <cstdarg>
#include <cstdio>
#include <string>

TRTLLM_NAMESPACE_BEGIN

namespace common
{

class Logger
{
public:
    enum Level
    {
        TRACE = 0,
        DEBUG = 1,
        INFO = 2,
        WARNING = 3,
        ERROR = 4
    };

    static Logger* getLogger()
    {
        static Logger l;
        return &l;
    }

    bool isEnabled(Level level) const
    {
        return level >= mLevel;
    }

    // upstream Logger::log is a variadic template; fmhaKernels.h calls
    // TLLM_LOG_WARNING("..." + std::string) which resolves to the two-arg
    // form here.
    void log(Level level, std::string const& msg) const
    {
        if (!isEnabled(level))
        {
            return;
        }
        std::fprintf(stderr, "[TRTLLM][%s] %s\n", levelName(level), msg.c_str());
    }

    void log(Level level, char const* format, ...) const __attribute__((format(printf, 3, 4)))
    {
        if (!isEnabled(level))
        {
            return;
        }
        std::fprintf(stderr, "[TRTLLM][%s] ", levelName(level));
        va_list args;
        va_start(args, format);
        std::vfprintf(stderr, format, args);
        va_end(args);
        std::fprintf(stderr, "\n");
    }

    void log(Level level, char const* format, va_list args) const
    {
        if (!isEnabled(level))
        {
            return;
        }
        std::fprintf(stderr, "[TRTLLM][%s] ", levelName(level));
        std::vfprintf(stderr, format, args);
        std::fprintf(stderr, "\n");
    }

private:
    Logger()
        : mLevel(initLevel())
    {
    }

    static Level initLevel()
    {
        char const* env = std::getenv("TLLM_LOG_LEVEL");
        std::string lvl = env ? env : "";
        if (lvl == "trace")
            return TRACE;
        if (lvl == "debug")
            return DEBUG;
        if (lvl == "info")
            return INFO;
        if (lvl == "error")
            return ERROR;
        return WARNING; // default (incl. "warning" or unset)
    }

    static char const* levelName(Level level)
    {
        switch (level)
        {
        case TRACE: return "TRACE";
        case DEBUG: return "DEBUG";
        case INFO: return "INFO";
        case WARNING: return "WARNING";
        case ERROR: return "ERROR";
        }
        return "UNKNOWN";
    }

    Level mLevel;
};

} // namespace common

TRTLLM_NAMESPACE_END

#define TLLM_LOG(level, ...)                                                                                           \
    do                                                                                                                 \
    {                                                                                                                  \
        if (tensorrt_llm::common::Logger::getLogger()->isEnabled(tensorrt_llm::common::Logger::level))                  \
        {                                                                                                              \
            tensorrt_llm::common::Logger::getLogger()->log(                                                            \
                tensorrt_llm::common::Logger::level, __VA_ARGS__);                                                     \
        }                                                                                                              \
    } while (0)

#define TLLM_LOG_TRACE(...) TLLM_LOG(TRACE, __VA_ARGS__)
#define TLLM_LOG_DEBUG(...) TLLM_LOG(DEBUG, __VA_ARGS__)
#define TLLM_LOG_INFO(...) TLLM_LOG(INFO, __VA_ARGS__)
#define TLLM_LOG_WARNING(...) TLLM_LOG(WARNING, __VA_ARGS__)
#define TLLM_LOG_ERROR(...) TLLM_LOG(ERROR, __VA_ARGS__)
