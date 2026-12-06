// S1 W-D: libdwfl stub for DeepJIT backtrace formatting.
//
// The B200 build host has no elfutils headers, and the
// W-D GEMM path never asks for a symbolized C++ backtrace. This stub gives
// deep_jit/utils/exception.hpp the declarations it takes addresses of;
// libdw.so.1 is dlopen-ed lazily at runtime and simply stays absent.
// English-only code (gate: scripts/check-code-english.sh).
#pragma once

#include <cstdint>
#include <sys/types.h>

typedef uint64_t Dwarf_Addr;
typedef uint64_t Dwarf_Word;
typedef uint64_t GElf_Addr;
typedef uint32_t GElf_Word;
typedef struct Dwfl Dwfl;
typedef struct Dwfl_Module Dwfl_Module;
typedef struct Dwfl_Line Dwfl_Line;
typedef struct Dwfl_Callbacks {
    int (*find_elf)(Dwfl_Module*, void**, const char*, Dwarf_Addr, char**);
    int (*find_debuginfo)(Dwfl_Module*, void**, const char*, Dwarf_Addr, const char*, const char*, GElf_Word, char**);
    int (*section_address)(Dwfl_Module*, void**, const char*, Dwarf_Addr, Dwarf_Addr*);
    const char* debuginfo_path;
} Dwfl_Callbacks;

extern "C" {
Dwfl* dwfl_begin(const Dwfl_Callbacks*);
int dwfl_linux_proc_report(Dwfl*, pid_t);
int dwfl_report_end(Dwfl*, int (*)(Dwfl_Module*, void**, const char*, Dwarf_Addr, void*), void*);
Dwfl_Module* dwfl_addrmodule(Dwfl*, Dwarf_Addr);
const char* dwfl_module_addrname(Dwfl_Module*, GElf_Addr);
Dwfl_Line* dwfl_module_getsrc(Dwfl_Module*, Dwarf_Addr);
const char* dwfl_lineinfo(Dwfl_Line*, Dwarf_Addr*, int*, int*, Dwarf_Addr*, Dwarf_Word*);
int dwfl_linux_proc_find_elf(Dwfl_Module*, void**, const char*, Dwarf_Addr, char**);
}
