// include/basalt/hip_compat/e4m3.h - FP8 E4M3 in software (gfx906 has no FP8), the same codes as NVIDIA's
// conversions: tests/hip/e4m3_test.cpp compares every input.
#pragma once
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define BASALT_E4M3_FN __host__ __device__ inline
#else
#define BASALT_E4M3_FN inline
#endif

namespace basalt::hip {

/// Nearest, ties to even; past 448 (infinity included) the largest finite code; any NaN is 0x7f.
BASALT_E4M3_FN uint8_t e4m3_from_float(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    const uint32_t s = (u >> 24) & 0x80u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return 0x7fu;
    if (a >= 0x43e00000u) return (uint8_t) (s | 0x7eu);   // 448
    if (a < 0x3c800000u) {                                // below 2^-6: steps of 2^-9
        const uint32_t e = a >> 23;
        if (e < 117) return (uint8_t) s;                  // below 2^-10, half a step
        const uint32_t m = (a & 0x7fffffu) | 0x800000u, sh = 141 - e, q = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        return (uint8_t) (s | (q + (rem > half || (rem == half && (q & 1u)) ? 1u : 0u)));
    }
    const uint32_t r = a + 0x7ffffu + ((a >> 20) & 1u);
    return (uint8_t) (s | ((r >> 20) - (120u << 3)));
}

/// The code's value as IEEE half bits (exact).
BASALT_E4M3_FN uint16_t e4m3_to_half(uint8_t c) {
    const uint32_t s = (uint32_t) (c & 0x80u) << 8, a = c & 0x7fu;
    if (a == 0x7fu) return 0x7fffu;
    if (a >= 8u) return (uint16_t) (s | ((a << 7) + (8u << 10)));
    if (a == 0u) return (uint16_t) s;
    const uint32_t k = a >= 4u ? 2u : a >= 2u ? 1u : 0u;   // a * 2^-9 = 1.m * 2^(k-9)
    return (uint16_t) (s | ((k + 6u) << 10) | ((a << (10u - k)) & 0x3ffu));
}

}  // namespace basalt::hip
