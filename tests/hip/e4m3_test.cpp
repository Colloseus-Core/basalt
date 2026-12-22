// tests/hip/e4m3_test.cpp - the HIP build's software E4M3 against NVIDIA's host conversions, on every input.
//     g++ -O2 -fopenmp -I/usr/local/cuda/include -Iinclude tests/hip/e4m3_test.cpp -o e4m3_test && ./e4m3_test
#include <cuda_fp8.h>

#include <cstdio>

#include "basalt/hip_compat/e4m3.h"

int main() {
    long bad = 0, bad_dec = 0;
#pragma omp parallel for reduction(+ : bad) schedule(static)
    for (long i = 0; i < (1L << 32); ++i) {
        const uint32_t u = (uint32_t) i;
        float f;
        std::memcpy(&f, &u, 4);
        const uint8_t want = (uint8_t) __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3), got = basalt::hip::e4m3_from_float(f);
        if (want != got && bad++ < 1) std::printf("%08x: NVIDIA %02x, ours %02x\n", u, want, got);
    }
    for (int c = 0; c < 256; ++c) {
        const uint16_t want = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3).x, got = basalt::hip::e4m3_to_half((uint8_t) c);
        if (want != got) { ++bad_dec; std::printf("code %02x: NVIDIA %04x, ours %04x\n", c, want, got); }
    }
    std::printf("e4m3: %ld of 2^32 floats differ, %ld of 256 codes differ\n", bad, bad_dec);
    return bad || bad_dec;
}
