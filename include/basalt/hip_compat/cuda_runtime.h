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
#ifndef __CUDACC__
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

#include "intrinsics.h"
