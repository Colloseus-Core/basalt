// include/basalt/hip_compat/cuda_fp8.h - NVIDIA's FP8 conversions, E4M3 with saturation only, in software.
#pragma once
#include "cuda_runtime.h"
#include "e4m3.h"

using __nv_fp8_storage_t = unsigned char;
using __nv_fp8x2_storage_t = unsigned short;
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0 };
enum __nv_saturation_t { __NV_SATFINITE = 1 };

namespace basalt::hip {
struct HalfBits {   // NVIDIA's __half_raw names its bits x, HIP's does not
    unsigned short x;
    __host__ __device__ operator __half_raw() const { __half_raw r; __builtin_memcpy(&r, &x, 2); return r; }
};
struct Half2Bits {
    unsigned x;
    __host__ __device__ operator __half2_raw() const { __half2_raw r; __builtin_memcpy(&r, &x, 4); return r; }
};
}  // namespace basalt::hip

__host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(float v, __nv_saturation_t, __nv_fp8_interpretation_t) {
    return basalt::hip::e4m3_from_float(v);
}
__host__ __device__ __forceinline__ __nv_fp8x2_storage_t __nv_cvt_float2_to_fp8x2(float2 v, __nv_saturation_t, __nv_fp8_interpretation_t) {
    return (__nv_fp8x2_storage_t) (basalt::hip::e4m3_from_float(v.x) | (basalt::hip::e4m3_from_float(v.y) << 8));
}
__host__ __device__ __forceinline__ basalt::hip::HalfBits __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t c, __nv_fp8_interpretation_t) {
    return {basalt::hip::e4m3_to_half(c)};
}
__host__ __device__ __forceinline__ basalt::hip::Half2Bits __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t c, __nv_fp8_interpretation_t) {
    return {(unsigned) basalt::hip::e4m3_to_half((uint8_t) c) | ((unsigned) basalt::hip::e4m3_to_half((uint8_t) (c >> 8)) << 16)};
}
__host__ __device__ __forceinline__ float2 __half22float2(basalt::hip::Half2Bits h) { return __half22float2(__half2((__half2_raw) h)); }

struct __nv_fp8_e4m3 {
    unsigned char __x;
    __nv_fp8_e4m3() = default;
    __host__ __device__ explicit __nv_fp8_e4m3(float v) : __x(basalt::hip::e4m3_from_float(v)) {}
    __host__ __device__ operator float() const { return __half2float(__half((__half_raw) __nv_cvt_fp8_to_halfraw(__x, __NV_E4M3))); }
};
struct __nv_fp8x2_e4m3 {
    unsigned short __x;
    __host__ __device__ explicit operator __half2() const { return __half2((__half2_raw) __nv_cvt_fp8x2_to_halfraw2(__x, __NV_E4M3)); }
    __host__ __device__ explicit operator float2() const { return __half22float2(__nv_cvt_fp8x2_to_halfraw2(__x, __NV_E4M3)); }
};
