// include/basalt/hip_compat/wave64.h - a whole AMD wave (64 lanes) for kernels written for the card itself; the CUDA names of
// intrinsics.h see two warps of 32 lanes in it.
#pragma once
#include <cstdint>

namespace basalt::hip {

/// `v` of lane `src` (0 .. 63) of this wave.
__device__ __forceinline__ float wave_read(float v, int src) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, v)));
}
__host__ __device__ constexpr int log2_floor(int p) { return p <= 1 ? 0 : 1 + log2_floor(p / 2); }

/// P values (a power of two) summed over each run of L lanes (a power of two up to 64) and left spread over the run: lane l
/// of it ends with v[0 .. P / L) = the totals of values l P / L .., or, with P < L, v[0] = the total of value l P / L.
template <int L, int P>
__device__ __forceinline__ void wave_sum(float (&v)[P], int lane) {
    static_assert(L >= 1 && L <= 64 && (L & (L - 1)) == 0 && (P & (P - 1)) == 0, "powers of two");
    int m = P;
#pragma unroll
    for (int o = L / 2; o > 0; o >>= 1) {
        const int peer = lane ^ o;
        if (m > 1) {
            m >>= 1;
            const bool upper = (lane & o) != 0;
#pragma unroll
            for (int i = 0; i < m; ++i) {
                const float a = v[i], b = v[i + m];   // values, not `? v[i] :`: that picks an address, and the array is indexed
                const float send = upper ? a : b, keep = upper ? b : a;
                v[i] = keep + wave_read(send, peer);
            }
        } else {
            v[0] += wave_read(v[0], peer);
        }
    }
}

// Four column sums over the wave's 16 row groups (lane = 4 x row group + column group): the lane ends with the total of
// column 2 bit5 + bit4 of its four.
__device__ __forceinline__ float col_sum(const float (&v)[4], int lane) {
    const bool u5 = (lane & 32) != 0, u4 = (lane & 16) != 0;
    const float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3];
    const float b0 = (u5 ? a2 : a0) + wave_read(u5 ? a0 : a2, lane ^ 32);
    const float b1 = (u5 ? a3 : a1) + wave_read(u5 ? a1 : a3, lane ^ 32);
    float c = (u4 ? b1 : b0) + wave_read(u4 ? b0 : b1, lane ^ 16);
    c += wave_read(c, lane ^ 8);
    return c + wave_read(c, lane ^ 4);
}
// and back: the four values, each held by the lanes col_sum left it with
__device__ __forceinline__ void col_spread(float c, int lane, float (&v)[4]) {
    const bool u5 = (lane & 32) != 0, u4 = (lane & 16) != 0;
    const float p = wave_read(c, lane ^ 16), b0 = u4 ? p : c, b1 = u4 ? c : p;
    const float q0 = wave_read(b0, lane ^ 32), q1 = wave_read(b1, lane ^ 32);
    v[0] = u5 ? q0 : b0; v[1] = u5 ? q1 : b1; v[2] = u5 ? b0 : q0; v[3] = u5 ? b1 : q1;
}

}  // namespace basalt::hip
