// include/basalt/kernels/mifp4_scale.hpp - the miFP4 v2 scale byte (GGUF type 145, one per 32 values) as a float.
#pragma once

#include <cstdint>

#include <cuda_runtime.h>

/// A miFP4 scale: sign, then a 7-bit code c in quarter octaves, 2^(c / 4 - 24); code 0 is zero. The CPU tier's
/// ggml_mifp4_scale (ggml_quants.c) returns the same float.
__device__ __forceinline__ float mifp4_scale(uint8_t e) {
    const unsigned c = e & 0x7fu;
    if (c == 0u) return 0.0f;
    const unsigned f = (c & 2u) ? ((c & 1u) ? 0x3fd744fdu : 0x3fb504f3u) : ((c & 1u) ? 0x3f9837f0u : 0x3f800000u);
    return __uint_as_float((f + (((c >> 2) - 24u) << 23)) | ((unsigned) (e & 0x80u) << 24));
}
