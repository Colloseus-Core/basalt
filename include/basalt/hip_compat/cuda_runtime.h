// include/basalt/hip_compat/cuda_runtime.h - stands in for NVIDIA's header in the HIP build (this folder comes first
// on the include path there). The CUDA build never sees it.
//
// Rule of this folder: a feature AMD does not have is left undefined, or reports "not available". It never compiles
// to something that silently computes another result.
#pragma once
#if !defined(OCML_BASIC_ROUNDED_OPERATIONS)
#error "basalt HIP: build with -DOCML_BASIC_ROUNDED_OPERATIONS, for the _ru / _rd / _rz arithmetic"
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>

#ifdef __noinline__
#undef __noinline__          // breaks libstdc++'s attribute names
#endif
#if defined(__HIP__) && !defined(__CUDACC__)   // host-only C++ files see it undefined, as with nvcc
#define __CUDACC__ 1         // after HIP's headers, which read it as "NVIDIA platform"
#endif
#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif
#ifndef __grid_constant__
#define __grid_constant__
#endif

#include "cuda_names.h"

#define cudaDeviceAttr hipDeviceAttribute_t
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaErrorNoKernelImageForDevice hipErrorNoBinaryForGpu

#define cudaDeviceProp hipDeviceProp_t

// CUDA converts a kernel's address to const void* by itself, HIP does not.
template <typename F>
inline hipError_t cudaFuncSetAttribute(F* kernel, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute((const void*) kernel, attr, value);
}
template <typename F>
inline hipError_t cudaFuncGetAttributes(hipFuncAttributes* out, F* kernel) {
    return hipFuncGetAttributes(out, (const void*) kernel);
}
// Programmatic dependent launch: every launch is the plain one here, where waiting and releasing are both no-ops.
__device__ __forceinline__ void cudaGridDependencySynchronize() {}
__device__ __forceinline__ void cudaTriggerProgrammaticLaunchCompletion() {}

#if defined(__HIP__)
#include "intrinsics.h"
#endif
#include "e4m3.h"
#if defined(__HIP__)
#include "asm_equiv.h"
#endif
#include "launch.h"

#if defined(__HIP__)
using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
__host__ __device__ __forceinline__ __hip_bfloat16 __float2bfloat16_rn(float v) {
    const unsigned short b = (unsigned short) basalt::hip::bf16_bits(v);
    __hip_bfloat16 r;
    __builtin_memcpy(&r, &b, 2);
    return r;
}
__host__ __device__ __forceinline__ __hip_bfloat162 __floats2bfloat162_rn(float lo, float hi) {
    const unsigned b = basalt::hip::bf16x2(hi, lo);
    __hip_bfloat162 r;
    __builtin_memcpy(&r, &b, 4);
    return r;
}

__host__ __device__ __forceinline__ __half2 __hmax2(__half2 a, __half2 b) {   // a NaN loses, as in CUDA
    const float2 x = __half22float2(a), y = __half22float2(b);
    return __floats2half2_rn(fmaxf(x.x, y.x), fmaxf(x.y, y.y));
}
#endif
