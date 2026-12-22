// include/basalt/hip_compat/cooperative_groups.h - block clusters do not exist on AMD: a kernel that joins one traps.
#pragma once
#include "cuda_runtime.h"
namespace cooperative_groups {
struct cluster_group {
    __device__ void sync() const { __builtin_trap(); }
    template <typename T>
    __device__ T* map_shared_rank(T* p, int) const { __builtin_trap(); return p; }
};
__device__ inline cluster_group this_cluster() { __builtin_trap(); return {}; }
}  // namespace cooperative_groups
