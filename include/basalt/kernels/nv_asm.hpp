// include/basalt/kernels/nv_asm.hpp - inline NVIDIA assembly in files the HIP build also compiles.
// There it becomes a trap: the host code never launches these kernels on AMD, and if it did the launch would fail
// instead of returning wrong numbers.
#pragma once
#if defined(__HIPCC__)
#define BASALT_NV_ASM(...) __builtin_trap()
#define BASALT_NV_ASM_VOLATILE(...) __builtin_trap()
#else
#define BASALT_NV_ASM(...) asm(__VA_ARGS__)
#define BASALT_NV_ASM_VOLATILE(...) asm volatile(__VA_ARGS__)
#endif
