// include/basalt/hip_compat/intrinsics.h - the device intrinsics of CUDA on a wave64 AMD GPU.
//
// The kernels are written for 32-lane warps with 32-bit lane masks. A gfx906 wave has 64 lanes, so one wave runs two
// logical warps side by side and every cross-lane operation here stays inside its half. Shuffles and reductions take
// whole warps only: a partial mask traps.
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx906__)
#error "basalt HIP: only gfx906 (MI50 / MI60) is ported"
#endif

namespace basalt::hip {

__device__ __forceinline__ unsigned wave_lane() { return __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u)); }

/// `v` of lane `lane` (0..31) of the caller's logical warp, any trivially copyable type of whole 32-bit words or less.
template <typename T>
__device__ __forceinline__ T shuffle(T v, unsigned lane) {
    const int src = (int) ((wave_lane() & 32u) | (lane & 31u));
    constexpr size_t n = (sizeof(T) + 3) / 4;
    uint32_t w[n] = {};
    __builtin_memcpy(w, &v, sizeof(T));
    for (size_t i = 0; i < n; ++i) w[i] = (uint32_t) __shfl((int) w[i], src);
    T out;
    __builtin_memcpy(&out, w, sizeof(T));
    return out;
}

/// Shuffles over less than a whole logical warp are not ported: stop instead of returning another lane's value.
__device__ __forceinline__ void whole_warp(unsigned mask, int width) {
    if (mask != 0xffffffffu || width != 32) __builtin_trap();
}
template <typename T>
__device__ __forceinline__ T shfl(unsigned m, T v, int lane, int width = 32) {
    whole_warp(m, width);
    return shuffle(v, (unsigned) lane);
}
template <typename T>
__device__ __forceinline__ T shfl_xor(unsigned m, T v, int bits, int width = 32) {
    whole_warp(m, width);
    return shuffle(v, (wave_lane() & 31u) ^ (unsigned) bits);
}
// CUDA: past the warp's end, down and up return the caller's own value.
template <typename T>
__device__ __forceinline__ T shfl_down(unsigned m, T v, unsigned d, int width = 32) {
    whole_warp(m, width);
    const unsigned me = wave_lane() & 31u;
    return shuffle(v, me + d < 32u ? me + d : me);
}
template <typename T>
__device__ __forceinline__ T shfl_up(unsigned m, T v, unsigned d, int width = 32) {
    whole_warp(m, width);
    const unsigned me = wave_lane() & 31u;
    return shuffle(v, me >= d ? me - d : me);
}

/// The predicate of each lane of the caller's logical warp (absent lanes: 0).
__device__ __forceinline__ unsigned ballot(unsigned mask, int p) {
    return (unsigned) (__ballot(p) >> (wave_lane() & 32u)) & mask;
}
__device__ __forceinline__ int all(unsigned mask, int p) { return ballot(mask, p) == ballot(mask, 1); }
__device__ __forceinline__ int any(unsigned mask, int p) { return ballot(mask, p) != 0; }

/// The lanes of the caller's logical warp whose value equals its own.
template <typename T>
__device__ __forceinline__ unsigned match_any(unsigned mask, T v) {
    const unsigned active = ballot(mask, 1);
    unsigned r = 0;
    for (unsigned l = 0; l < 32; ++l) {
        const bool same = shuffle(v, l) == v;
        const unsigned m = ballot(mask, same);
        if (same && ((active >> l) & 1u)) r = m;
    }
    return r;
}

template <typename T, typename F>
__device__ __forceinline__ T reduce(unsigned m, T v, F f) {
    static_assert(sizeof(T) == 4 && T(1) / T(2) == T(0), "32-bit integers only, as in CUDA");
    for (int bits = 1; bits < 32; bits <<= 1) v = f(v, shfl_xor(m, v, bits));
    return v;
}
template <typename T>
__device__ __forceinline__ T reduce_add(unsigned m, T v) { return reduce(m, v, [](T a, T b) { return a + b; }); }
template <typename T>
__device__ __forceinline__ T reduce_max(unsigned m, T v) { return reduce(m, v, [](T a, T b) { return a > b ? a : b; }); }
template <typename T>
__device__ __forceinline__ T reduce_min(unsigned m, T v) { return reduce(m, v, [](T a, T b) { return a < b ? a : b; }); }
template <typename T>
__device__ __forceinline__ T reduce_or(unsigned m, T v) { return reduce(m, v, [](T a, T b) { return a | b; }); }

/// CUDA's __dp4a on signed operands: four signed byte products added to c, wrapping.
__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if defined(__gfx906__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    for (int i = 0; i < 4; ++i) c += (int) (int8_t) (a >> (8 * i)) * (int) (int8_t) (b >> (8 * i));
    return c;
#endif
}
__device__ __forceinline__ unsigned dp4a(unsigned a, unsigned b, unsigned c) {
#if defined(__gfx906__)
    return __builtin_amdgcn_udot4(a, b, c, false);
#else
    for (int i = 0; i < 4; ++i) c += ((a >> (8 * i)) & 255u) * ((b >> (8 * i)) & 255u);
    return c;
#endif
}

/// Bytes of (y:x), each chosen by the low three bits of a nibble of s.  HIP's own __byte_perm goes through the stack.
__device__ __forceinline__ unsigned byte_perm(unsigned x, unsigned y, unsigned s) {
    unsigned c = s & 0xffffu;
    c = (c | (c << 8)) & 0x00ff00ffu;
    c = (c | (c << 4)) & 0x07070707u;
#if defined(__gfx906__)
    return __builtin_amdgcn_perm(y, x, c);
#else
    const unsigned long long v = ((unsigned long long) y << 32) | x;
    unsigned r = 0;
    for (int i = 0; i < 32; i += 8) r |= ((unsigned) (v >> (8 * ((c >> i) & 7u))) & 255u) << i;
    return r;
#endif
}
/// The IQ4_NL values of a word's four low nibbles (x) and of its four high ones (y).
__device__ __forceinline__ int2 iq4nl_lookup(unsigned q) {
#if defined(__gfx906__)
    const auto four = [](unsigned n) {   // n: one index a byte, 0..15
        const unsigned s = n & 0x07070707u;
        const unsigned lo = __builtin_amdgcn_perm(0xf6eaddcfu, 0xbfad9881u, s), hi = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, s);
        return (int) __builtin_amdgcn_perm(hi, lo, ((n >> 1) & 0x04040404u) | 0x03020100u);
    };
    return make_int2(four(q & 0x0f0f0f0fu), four((q >> 4) & 0x0f0f0f0fu));
#else
    return make_int2((int) q, 0);   // the host pass only parses it
#endif
}

// CUDA's byte SIMD: four independent bytes in a word.
__host__ __device__ __forceinline__ unsigned vadd4(unsigned a, unsigned b) {
    return ((a & 0x7f7f7f7fu) + (b & 0x7f7f7f7fu)) ^ ((a ^ b) & 0x80808080u);
}
__host__ __device__ __forceinline__ unsigned vsub4(unsigned a, unsigned b) {
    return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);
}
/// 0xff in each byte where a and b differ, 0 elsewhere.
__host__ __device__ __forceinline__ unsigned vcmpne4(unsigned a, unsigned b) {
    const unsigned x = a ^ b, hi = (((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x) & 0x80808080u;
    return (hi >> 7) * 255u;
}
/// Signed bytes, saturating.
__host__ __device__ __forceinline__ unsigned vsubss4(unsigned a, unsigned b) {
    unsigned r = 0;
    for (int i = 0; i < 32; i += 8) {
        int d = (int) (int8_t) (a >> i) - (int) (int8_t) (b >> i);
        d = d > 127 ? 127 : d < -128 ? -128 : d;
        r |= ((unsigned) d & 255u) << i;
    }
    return r;
}

/// |signed byte|, -128 staying 0x80, as CUDA's non-saturating form.
__host__ __device__ __forceinline__ unsigned vabs4(unsigned a) {
    const unsigned m = ((a >> 7) & 0x01010101u) * 255u;
    return vsub4(a ^ m, m);
}

// Cache hints: the plain load is the same value. __ldcv must reread memory another agent writes: volatile.
template <typename T>
__device__ __forceinline__ T load(const T* p) { return *p; }
template <typename T>
__device__ __forceinline__ T load_volatile(const T* p) {
    static_assert(sizeof(T) % 4 == 0, "volatile load of whole words, each read once");
    uint32_t w[sizeof(T) / 4];
    for (size_t i = 0; i < sizeof(T) / 4; ++i) w[i] = ((const volatile uint32_t*) p)[i];
    T out;
    __builtin_memcpy(&out, w, sizeof(T));
    return out;
}

}  // namespace basalt::hip

#define __shfl_sync(...) ::basalt::hip::shfl(__VA_ARGS__)
#define __shfl_xor_sync(...) ::basalt::hip::shfl_xor(__VA_ARGS__)
#define __shfl_down_sync(...) ::basalt::hip::shfl_down(__VA_ARGS__)
#define __shfl_up_sync(...) ::basalt::hip::shfl_up(__VA_ARGS__)
#define __syncwarp(...) __syncwarp_basalt()
__device__ __forceinline__ void __syncwarp_basalt() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "workgroup"); }
#define __dp4a(...) ::basalt::hip::dp4a(__VA_ARGS__)
#define __ldg(...) ::basalt::hip::load(__VA_ARGS__)
#define __ldcg(...) ::basalt::hip::load(__VA_ARGS__)
#define __ldcs(...) ::basalt::hip::load(__VA_ARGS__)
#define __ldcv(...) ::basalt::hip::load_volatile(__VA_ARGS__)
#define __vadd4(a, b) ::basalt::hip::vadd4(a, b)
#define __vsub4(a, b) ::basalt::hip::vsub4(a, b)
#define __vcmpne4(a, b) ::basalt::hip::vcmpne4(a, b)
#define __vsubss4(a, b) ::basalt::hip::vsubss4(a, b)
#define __trap() __builtin_trap()
#define __byte_perm(x, y, s) ::basalt::hip::byte_perm((unsigned) (x), (unsigned) (y), (unsigned) (s))
#define __popc(x) __builtin_popcount(x)
#define __nanosleep(ns) __builtin_amdgcn_s_sleep(1)
#define __ballot_sync(...) ::basalt::hip::ballot(__VA_ARGS__)
#define __all_sync(...) ::basalt::hip::all(__VA_ARGS__)
#define __any_sync(...) ::basalt::hip::any(__VA_ARGS__)
#define __reduce_add_sync(...) ::basalt::hip::reduce_add(__VA_ARGS__)
#define __reduce_max_sync(...) ::basalt::hip::reduce_max(__VA_ARGS__)
#define __reduce_min_sync(...) ::basalt::hip::reduce_min(__VA_ARGS__)
#define __reduce_or_sync(...) ::basalt::hip::reduce_or(__VA_ARGS__)
#define __cvta_generic_to_shared(p) ::basalt::hip::shared_address((const void*) (p))
#define __vabs4(a) ::basalt::hip::vabs4(a)
#define __vcmpeq4(a, b) (~::basalt::hip::vcmpne4(a, b))
#define __stcs(p, v) ((void) (*(p) = (v)))
#define __match_any_sync(...) ::basalt::hip::match_any(__VA_ARGS__)
// the compiler's own division and square root round to nearest (hipcc's default); HIP lacks the named forms
#define __fdiv_rn(a, b) ((float) (a) / (float) (b))
#define __ddiv_rn(a, b) ((double) (a) / (double) (b))
#define __dsqrt_rn(a) __builtin_sqrt((double) (a))
#define __fsqrt_rn(a) __builtin_sqrtf((float) (a))
#define __frcp_rn(a) (1.0f / (float) (a))
#define __drcp_rn(a) (1.0 / (double) (a))
enum { __NV_ATOMIC_ACQ_REL = __ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE = 0 };
#define __nv_atomic_fetch_add(p, v, order, scope) __atomic_fetch_add(p, v, order)
