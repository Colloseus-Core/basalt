// include/basalt/hip_compat/asm_equiv.h - what an NVIDIA instruction written as inline assembly does, in C++, for
// BASALT_NV_ASM_OR (include/basalt/kernels/nv_asm.hpp).
#pragma once

namespace basalt::hip {

using LocalWord = __attribute__((address_space(3))) uint32_t;
/// The 32-bit address of a __shared__ object, as __cvta_generic_to_shared gives it, and back.
__device__ __forceinline__ unsigned shared_address(const void* p) {
    return (unsigned) (uintptr_t) (__attribute__((address_space(3))) const char*) p;
}
/// cp.async: `src_bytes` of `bytes` copied, the rest zeroed. Done when it returns, so commit and wait are no-ops.
__device__ __forceinline__ void cp_async(unsigned dst, const void* src, int bytes, int src_bytes) {
    auto* d = (LocalWord*) dst;
    const auto* s = (const uint32_t*) src;
    for (int i = 0; i < bytes / 4; ++i) d[i] = 4 * i < src_bytes ? s[i] : 0u;
}
__device__ __forceinline__ void cp_async(unsigned dst, const void* src, int bytes) { cp_async(dst, src, bytes, bytes); }

/// Nanoseconds for time limits only: 10 ns a tick. The counter's rate is not measured here; if it is slower the limits are
/// longer than written, never shorter.
__device__ __forceinline__ unsigned long long global_ns() { return __builtin_readsteadycounter() * 10ull; }

template <typename M, typename T>
__device__ __forceinline__ void ld(T& out, const void* p) { out = (T) *(const M*) p; }
template <typename T>
__device__ __forceinline__ void ldn(const void* p, T& a, T& b) { const T* q = (const T*) p; a = q[0]; b = q[1]; }
template <typename T>
__device__ __forceinline__ void ldn(const void* p, T& a, T& b, T& c, T& d) { ldn(p, a, b); ldn((const T*) p + 2, c, d); }
template <typename T>
__device__ __forceinline__ void ldn(const void* p, T& a, T& b, T& c, T& d, T& e, T& f, T& g, T& h) {
    ldn(p, a, b, c, d);
    ldn((const T*) p + 4, e, f, g, h);
}
template <typename T>
__device__ __forceinline__ void stn(void* p, T a, T b, T c, T d) { T* q = (T*) p; q[0] = a; q[1] = b; q[2] = c; q[3] = d; }

// Atomic and ordered accesses, always at system scope: at least as strong as the .gpu forms.
template <typename M, typename T>
__device__ __forceinline__ void ld_acquire(T& out, const void* p) { out = (T) __atomic_load_n((const M*) p, __ATOMIC_ACQUIRE); }
template <typename M, typename T>
__device__ __forceinline__ void ld_relaxed(T& out, const void* p) { out = (T) __atomic_load_n((const M*) p, __ATOMIC_RELAXED); }
template <typename M, typename T>
__device__ __forceinline__ void st_release(void* p, T v) { __atomic_store_n((M*) p, (M) v, __ATOMIC_RELEASE); }
template <typename M, typename T>
__device__ __forceinline__ void st_relaxed(void* p, T v) { __atomic_store_n((M*) p, (M) v, __ATOMIC_RELAXED); }
__device__ __forceinline__ unsigned add_release(void* p, unsigned v) { return __atomic_fetch_add((unsigned*) p, v, __ATOMIC_RELEASE); }
__device__ __forceinline__ unsigned add_acq_rel(void* p, unsigned v) { return __atomic_fetch_add((unsigned*) p, v, __ATOMIC_ACQ_REL); }

/// prmt.b32: byte i of the result is byte (sel nibble i, 0..3 of a, 4..7 of b); a nibble's top bit repeats the sign.
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned sel) {
    const unsigned r = byte_perm(a, b, sel);
    unsigned m = sel & 0x8888u;   // the bytes that repeat their sign bit
    m = (m | (m << 8)) & 0x00ff00ffu;
    m = ((m | (m << 4)) & 0x08080808u) >> 3;
    const unsigned s = (r >> 7) & 0x01010101u;
    m = (m << 8) - m;
    return (r & ~m) | (((s << 8) - s) & m);
}

__host__ __device__ __forceinline__ unsigned bf16_bits(float v) {   // nearest, ties to even
    uint32_t u;
    __builtin_memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__host__ __device__ __forceinline__ float bf16_value(unsigned b) {
    const uint32_t u = b << 16;
    float v;
    __builtin_memcpy(&v, &u, 4);
    return v;
}
__host__ __device__ __forceinline__ unsigned bf16x2(float hi, float lo) { return (bf16_bits(hi) << 16) | bf16_bits(lo); }
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) {
    return bf16x2(bf16_value(a >> 16) * bf16_value(b >> 16), bf16_value(a & 0xffffu) * bf16_value(b & 0xffffu));
}
__device__ __forceinline__ unsigned e4m3x2_f16x2(unsigned c) {
    return (unsigned) e4m3_to_half((uint8_t) c) | ((unsigned) e4m3_to_half((uint8_t) (c >> 8)) << 16);
}
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f) {
    __half_raw l, u;
    const unsigned short lo = (unsigned short) f, hi = (unsigned short) (f >> 16);
    __builtin_memcpy(&l, &lo, 2);
    __builtin_memcpy(&u, &hi, 2);
    return bf16x2(__half2float(__half(u)), __half2float(__half(l)));
}

}  // namespace basalt::hip
