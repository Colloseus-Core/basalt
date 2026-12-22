// include/basalt/kernels/nv_asm.hpp - inline NVIDIA assembly in files the HIP build also compiles.
//
// BASALT_NV_ASM_OR((what it does in C++), "the instruction" : outputs : inputs) runs the C++ on AMD. BASALT_NV_ASM has no
// equivalent there (tensor cores, TMA, clusters) and becomes a trap: a kernel that reaches it fails instead of returning
// wrong numbers.
#pragma once
#if defined(__HIPCC__)
#define BASALT_NV_ASM(...) __builtin_trap()
#define BASALT_NV_ASM_VOLATILE(...) __builtin_trap()
#define BASALT_NV_ASM_OR(amd, ...) ((void) amd)
#define BASALT_NV_ASM_VOLATILE_OR(amd, ...) ((void) amd)
#else
#define BASALT_NV_ASM(...) asm(__VA_ARGS__)
#define BASALT_NV_ASM_VOLATILE(...) asm volatile(__VA_ARGS__)
#define BASALT_NV_ASM_OR(amd, ...) asm(__VA_ARGS__)
#define BASALT_NV_ASM_VOLATILE_OR(amd, ...) asm volatile(__VA_ARGS__)
#endif
