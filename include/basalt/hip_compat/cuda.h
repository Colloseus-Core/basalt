// include/basalt/hip_compat/cuda.h - the driver names of files that build TMA descriptors. AMD has no TMA: encoding one
// reports "not supported", so those kernels are never launched.
#pragma once
#include "cuda_runtime.h"
#include <cstddef>
struct CUtensorMap { alignas(64) unsigned long long opaque[16]; };
using CUresult = hipError_t;
using cuuint32_t = unsigned int;
using cuuint64_t = unsigned long long;
#undef CUDA_SUCCESS
#define CUDA_SUCCESS hipSuccess
#define CUDA_ERROR_OUT_OF_MEMORY hipErrorOutOfMemory
#define CUDA_ERROR_NOT_FOUND hipErrorNotFound
#define CUDA_ERROR_NOT_SUPPORTED hipErrorNotSupported
#define CUDAAPI
enum CUtensorMapDataType { CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_DATA_TYPE_UINT16, CU_TENSOR_MAP_DATA_TYPE_UINT64, CU_TENSOR_MAP_DATA_TYPE_FLOAT32 };
enum CUtensorMapInterleave { CU_TENSOR_MAP_INTERLEAVE_NONE };
enum CUtensorMapSwizzle { CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_SWIZZLE_128B };
enum CUtensorMapL2promotion { CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B };
enum CUtensorMapFloatOOBfill { CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE };
template <typename... A>
inline CUresult cuTensorMapEncodeTiled(A&&...) { return CUDA_ERROR_NOT_SUPPORTED; }
inline CUresult cuGetErrorName(CUresult, const char** name) { *name = "not supported on AMD"; return CUDA_SUCCESS; }
// asked for cuTensorMapEncodeTiled's address: there is none
inline hipError_t cudaGetDriverEntryPointByVersion(const char*, void** fn, unsigned, unsigned long long,
                                                   hipDriverEntryPointQueryResult* r = nullptr) {
    *fn = nullptr;
    if (r) *r = hipDriverEntryPointSymbolNotFound;
    return hipErrorNotSupported;
}
using CUfunction = void*;

// The driver's entry points are looked up by name and found missing (above): only their types are needed. Virtual memory
// ranges are therefore reported as unsupported and the engine takes plain allocations.
using CUdevice = int;
using CUdeviceptr = unsigned long long;
using CUdevice_attribute = int;
using CUmemGenericAllocationHandle = unsigned long long;
using CUmemAllocationGranularity_flags = int;
struct CUmemLocation { int type, id; };
struct CUmemAllocationProp { int type, requestedHandleTypes; CUmemLocation location; };
struct CUmemAccessDesc { CUmemLocation location; int flags; };
enum { CU_MEM_ALLOCATION_TYPE_PINNED = 1, CU_MEM_LOCATION_TYPE_DEVICE = 1, CU_MEM_LOCATION_TYPE_HOST_NUMA = 3,
       CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3, CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED = 1,
       CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID = 134,
       CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 141 };
