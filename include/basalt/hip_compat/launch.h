// include/basalt/hip_compat/launch.h - cudaLaunchKernelEx. Programmatic serialization only overlaps launches, so the plain
// launch gives the same result; a cluster launch is refused.
#pragma once

enum cudaLaunchAttributeID { cudaLaunchAttributeProgrammaticStreamSerialization, cudaLaunchAttributeClusterDimension, cudaLaunchAttributeCooperative };
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id;
    union {
        struct { unsigned x, y, z; } clusterDim;
        int programmaticStreamSerializationAllowed;
        int cooperative;
    } val;
};
struct cudaLaunchConfig_t {
    dim3 gridDim, blockDim;
    size_t dynamicSmemBytes = 0;
    hipStream_t stream = nullptr;
    cudaLaunchAttribute* attrs = nullptr;
    unsigned numAttrs = 0;
};
#if defined(__HIP__)
template <typename... K, typename... A>
inline hipError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* c, void (*kernel)(K...), A&&... args) {
    for (unsigned i = 0; i < c->numAttrs; ++i)
        if (c->attrs[i].id != cudaLaunchAttributeProgrammaticStreamSerialization) return hipErrorNotSupported;
    kernel<<<c->gridDim, c->blockDim, c->dynamicSmemBytes, c->stream>>>(static_cast<K>(args)...);
    return hipPeekAtLastError();
}
#endif
template <typename F>
inline hipError_t cudaOccupancyMaxActiveClusters(int* n, F*, const cudaLaunchConfig_t*) { *n = 0; return hipErrorNotSupported; }
#define cudaErrorInvalidClusterSize hipErrorNotSupported
#define cudaSharedmemCarveoutMaxShared 100
#define __cluster_dims__(...)

// Host calls whose parameters differ.
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* ex, hipGraph_t g, unsigned long long flags = 0) { return hipGraphInstantiateWithFlags(ex, g, flags); }
inline hipError_t cudaGraphInstantiate(hipGraphExec_t* ex, hipGraph_t g, hipGraphNode_t* node, char* log, size_t n) { return hipGraphInstantiate(ex, g, node, log, n); }
struct cudaGraphExecUpdateResultInfo { hipGraphExecUpdateResult result; hipGraphNode_t errorNode; };
inline hipError_t cudaGraphExecUpdate(hipGraphExec_t ex, hipGraph_t g, cudaGraphExecUpdateResultInfo* i) { return hipGraphExecUpdate(ex, g, &i->errorNode, &i->result); }
template <typename T>
inline hipError_t cudaMallocHost(T** p, size_t bytes, unsigned flags = 0) { return hipHostMalloc((void**) p, bytes, flags); }
inline hipError_t cudaInitDevice(int, unsigned, unsigned) { return hipSuccess; }   // HIP has no context to create
template <typename D, typename S>
inline hipError_t cudaMemcpyBatchAsync(D** dst, S** src, size_t* bytes, size_t n, hipMemcpyAttributes*, size_t*, size_t, hipStream_t s) {
    for (size_t i = 0; i < n; ++i)
        if (const hipError_t e = hipMemcpyAsync((void*) dst[i], (const void*) src[i], bytes[i], hipMemcpyDefault, s)) return e;
    return hipSuccess;
}
