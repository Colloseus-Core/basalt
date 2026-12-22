// include/basalt/core/amd_paths.hpp - whether the engine takes only the kernels an AMD card can run: no tensor cores, no TMA,
// no thread-block clusters.  Always in the HIP build; `--exp amd_paths=1` takes the same ones on an NVIDIA card, to check them.
#pragma once
#include "basalt/core/diag.hpp"
namespace basalt::core {
#if defined(BASALT_HIP)
inline bool amd_paths() { return true; }
#else
inline bool amd_paths() { return exp_flag("amd_paths", 0) != 0; }
#endif
}  // namespace basalt::core
