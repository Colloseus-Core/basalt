// src/kernels/cuda/mmvq_amd.cu - miFP4, IQ4_XS and Q8_0 matrix x vector products in whole waves of 64 lanes.
//
// A lane takes one run of 32 weights: 64 lanes hold a row of 2048 (or four of 512), and each takes several rows, so the
// activations are loaded once for all of them.  Two things about the card set the shapes:
//   - a launch pays for each block it sends out, not for each wave: blocks have 4 waves (2048 blocks of one wave cost 6.8 us
//     before any work, 512 blocks of four 2.9 us);
//   - there is no shared memory and no barrier where the sums fit in a wave.
// The integer sums are the portable kernels'; the float sum of a row runs in another order (last bits).
#include "mmvq_amd.hpp"

#if defined(BASALT_HIP)
#include "basalt/core/diag.hpp"
#include "basalt/hip_compat/wave64.h"
#include "basalt/kernels/mifp4_scale.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>

namespace basalt::kernels {
namespace {
using namespace basalt::hip;

// 32 weights as stored
template <int TY> struct Raw;
// mifp4_scale, bit for bit, in plain integer operations (no faster than its `? :`: tests/hip/fmt_test.cu)
__device__ __forceinline__ float scale_bits(uint32_t e) {
    const uint32_t c = e & 0x7fu, b0 = 0u - (c & 1u), b1 = 0u - ((c >> 1) & 1u);
    const uint32_t f = 0x3f800000u ^ (b0 & (0x3f800000u ^ 0x3f9837f0u)) ^ (b1 & (0x3f800000u ^ 0x3fb504f3u)) ^
                       (b0 & b1 & (0x3f800000u ^ 0x3f9837f0u ^ 0x3fb504f3u ^ 0x3fd744fdu));
    const uint32_t v = (f + (((c >> 2) - 24u) << 23)) | ((e & 0x80u) << 24);
    return c == 0u ? 0.0f : __uint_as_float(v);
}
template <> struct Raw<145> {
    static constexpr size_t row_bytes(int n) { return (size_t) n / 256 * 136; }
    uint4 q;
    uint32_t e;
    __device__ __forceinline__ void load(const uint8_t* row, int b) {
        const uint8_t* p = row + (b >> 3) * 136;
        q = *reinterpret_cast<const uint4*>(p + 8 + 16 * (b & 7));
        e = p[b & 7];
    }
};
// IQ4_XS: the same codes; the scale is the block's f16 times a 6-bit factor, its bits in two of the header's fields
template <> struct Raw<23> {
    static constexpr size_t row_bytes(int n) { return (size_t) n / 256 * 136; }
    uint4 q;
    uint2 h;
    int g;
    __device__ __forceinline__ void load(const uint8_t* row, int b) {
        const uint8_t* p = row + (b >> 3) * 136;
        q = *reinterpret_cast<const uint4*>(p + 8 + 16 * (b & 7));
        h = *reinterpret_cast<const uint2*>(p);
        g = b & 7;
    }
};
template <> struct Raw<8> {
    static constexpr size_t row_bytes(int n) { return (size_t) n / 32 * 34; }
    uint4 a, b4;
    uint32_t c, sh;
    uint16_t d;
    // whole words only: the codes start 2 bytes off a word in every other block, and such loads run at half speed
    __device__ __forceinline__ void load(const uint8_t* row, int b) {
        const uint8_t* p = row + b * 34;   // rows start on a word
        sh = (b & 1) ? 0u : 2u;
        const uint32_t* q = reinterpret_cast<const uint32_t*>(p + 2 - sh);
        d = *reinterpret_cast<const uint16_t*>(p);
        a = *reinterpret_cast<const uint4*>(q);
        b4 = *reinterpret_cast<const uint4*>(q + 4);
        c = q[8];
    }
};
// and as int8 words with their scale
struct Run {
    uint32_t w[8];
    float d;
    __device__ __forceinline__ Run() {}
    __device__ __forceinline__ explicit Run(const Raw<145>& r) {
        codes(r.q);
        d = scale_bits(r.e);
    }
    __device__ __forceinline__ explicit Run(const Raw<23>& r) {
        codes(r.q);
        const uint32_t ls = ((r.h.y >> (4 * r.g)) & 15u) | (((r.h.x >> (16 + 2 * r.g)) & 3u) << 4);
        d = __half2float(__ushort_as_half((uint16_t) r.h.x)) * (float) ((int) ls - 32);
    }
    __device__ __forceinline__ void codes(const uint4& c) {
        const uint32_t q[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = iq4nl_lookup(q[j]);
            w[j] = (uint32_t) v.x;
            w[4 + j] = (uint32_t) v.y;
        }
    }
    __device__ __forceinline__ explicit Run(const Raw<8>& r) {
        const uint32_t q[9] = {r.a.x, r.a.y, r.a.z, r.a.w, r.b4.x, r.b4.y, r.b4.z, r.b4.w, r.c};
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = __builtin_amdgcn_alignbyte(q[j + 1], q[j], r.sh);
        d = __half2float(__ushort_as_half(r.d));
    }
};
// 32 activations: a q8_1 block, {f16 scale, f16, 32 x int8}
struct Act {
    uint32_t w[8];
    float d;
    __device__ __forceinline__ void load(const uint8_t* x, int b) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(x + b * 36);
        const uint4 u = *reinterpret_cast<const uint4*>(p), v = *reinterpret_cast<const uint4*>(p + 4);
        d = __half2float(__ushort_as_half((uint16_t) u.x));
        w[0] = u.y; w[1] = u.z; w[2] = u.w; w[3] = v.x; w[4] = v.y; w[5] = v.z; w[6] = v.w;
        w[7] = p[8];
    }
};
__device__ __forceinline__ float dot(const Run& r, const Act& a) {
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = __dp4a((int) r.w[j], (int) a.w[j], s);
    return r.d * a.d * (float) s;
}

constexpr int WAVES = 4;

// LPR lanes a row (n_in = 32 LPR PH), PH runs of the row a lane, M rows a lane, TT tokens a block.
template <int TY, int LPR, int PH, int M, int TT>
__global__ void __launch_bounds__(64 * WAVES) mmvq_amd_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x,
                                                              float* __restrict__ y, int n_out, int t_base) {
    constexpr int SUB = 64 / LPR, RW = M * SUB, NIN = 32 * LPR * PH;
    const int id = threadIdx.x, lane = id & 63, r0 = ((int) blockIdx.x * WAVES + (id >> 6)) * RW, sub = lane / LPR, b0 = lane % LPR;
    const int t0 = t_base + (int) blockIdx.y * TT;
    Raw<TY> raw[M][PH];
    Act a[TT][PH];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int h = 0; h < PH; ++h) a[t][h].load(x + (size_t) (t0 + t) * (NIN / 32 * 36), b0 + h * LPR);
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int h = 0; h < PH; ++h) raw[m][h].load(w + (size_t) min(r0 + m * SUB + sub, n_out - 1) * Raw<TY>::row_bytes(NIN), b0 + h * LPR);
    float v[TT][M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int t = 0; t < TT; ++t) v[t][m] = 0.0f;
#pragma unroll
        for (int h = 0; h < PH; ++h) {
            const Run r(raw[m][h]);
#pragma unroll
            for (int t = 0; t < TT; ++t) v[t][m] += dot(r, a[t][h]);
        }
    }
    constexpr int EACH = LPR / M;   // lanes that end with the same row
    static_assert(EACH >= 1, "a lane ends with one row");
    const int row = r0 + (b0 / EACH) * SUB + sub;
    const bool own = b0 % EACH == 0 && row < n_out;
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        wave_sum<LPR, M>(v[t], lane);
        if (own) y[(size_t) (t0 + t) * n_out + row] = v[t][0];
    }
}

template <int TY, int LPR, int PH, int M>
void launch(const void* w, const void* x, float* y, int n_out, int T, cudaStream_t s) {
    const unsigned g = (unsigned) ((n_out + WAVES * M * (64 / LPR) - 1) / (WAVES * M * (64 / LPR)));
    const auto* W = (const uint8_t*) w;
    const auto* X = (const uint8_t*) x;
    const int full = T / 4 * 4;
    if (full > 0) mmvq_amd_kernel<TY, LPR, PH, M, 4><<<dim3(g, (unsigned) (full / 4)), 64 * WAVES, 0, s>>>(W, X, y, n_out, 0);
    switch (T - full) {
        case 1: mmvq_amd_kernel<TY, LPR, PH, M, 1><<<g, 64 * WAVES, 0, s>>>(W, X, y, n_out, full); break;
        case 2: mmvq_amd_kernel<TY, LPR, PH, M, 2><<<g, 64 * WAVES, 0, s>>>(W, X, y, n_out, full); break;
        case 3: mmvq_amd_kernel<TY, LPR, PH, M, 3><<<g, 64 * WAVES, 0, s>>>(W, X, y, n_out, full); break;
        default: break;
    }
}
template <int TY>
bool launch_shape(const void* w, const void* x, float* y, int n_in, int n_out, int T, cudaStream_t s) {
    if (n_in == 2048 && n_out >= 4096) launch<TY, 64, 1, 8>(w, x, y, n_out, T, s);
    else if (n_in == 2048) launch<TY, 64, 1, 4>(w, x, y, n_out, T, s);
    else if (n_in == 4096) launch<TY, 64, 2, 4>(w, x, y, n_out, T, s);
    else if (n_in == 512) launch<TY, 16, 1, 4>(w, x, y, n_out, T, s);
    else return false;
    return true;
}

// ---- BF16 rows on f32 activations: four rows a wave, a lane 32 values of each
struct BfRows {
    const float* x; const uint16_t* w0; const uint16_t* w1; float* y0; float* y1;
    int64_t ldx, ldy0, ldy1;
    int n0, n1;
};
template <int TT>
__global__ void __launch_bounds__(64 * WAVES) mmvf_amd_kernel(const BfRows a, int t0) {
    constexpr int M = 4;
    const int id = threadIdx.x, lane = id & 63, r0 = ((int) blockIdx.x * WAVES + (id >> 6)) * M, n = a.n0 + a.n1;
    const int turn = id >> 6;   // a row spans half the memory channels: the waves of a block do not start on the same half
    const uint4* wr[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const int r = min(r0 + ((m + turn) & (M - 1)), n - 1);
        wr[m] = reinterpret_cast<const uint4*>(r < a.n0 ? a.w0 + (size_t) r * 2048 : a.w1 + (size_t) (r - a.n0) * 2048) + lane * 4;
    }
    uint4 w[M][4];
    float4 x[TT][8];
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i) w[m][i] = wr[m][i];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) x[t][i] = reinterpret_cast<const float4*>(a.x + (size_t) (t0 + t) * a.ldx)[lane * 8 + i];
    const auto lo = [](uint32_t v) { return __uint_as_float(v << 16); };
    const auto hi = [](uint32_t v) { return __uint_as_float(v & 0xffff0000u); };
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        float v[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 q = w[m][i];
                const float4 p = x[t][2 * i], r = x[t][2 * i + 1];
                s = fmaf(lo(q.x), p.x, s); s = fmaf(hi(q.x), p.y, s); s = fmaf(lo(q.y), p.z, s); s = fmaf(hi(q.y), p.w, s);
                s = fmaf(lo(q.z), r.x, s); s = fmaf(hi(q.z), r.y, s); s = fmaf(lo(q.w), r.z, s); s = fmaf(hi(q.w), r.w, s);
            }
            v[m] = s;
        }
        wave_sum<64, M>(v, lane);
        const int r = r0 + (((lane >> 4) + turn) & (M - 1));
        if ((lane & 15) == 0 && r < n) {
            if (r < a.n0) a.y0[(size_t) (t0 + t) * a.ldy0 + r] = v[0];
            else a.y1[(size_t) (t0 + t) * a.ldy1 + (r - a.n0)] = v[0];
        }
    }
}

// ---- the grouped experts: hidden 2048, ff 512, [gate | up | down] rows
constexpr int EH = 2048, EF = 512, GU_WAVES = 8;

// A block takes 32 gate rows and the 32 up rows beside them, 4 + 4 a wave, for a group's entries one after the other, and
// writes silu(gate) * up as one q8_1 block.
template <int TY>
__global__ void __launch_bounds__(64 * GU_WAVES) expert_gu_amd_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                      const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                                                      const int32_t* __restrict__ ent_tok, const uint8_t* __restrict__ x,
                                                                      size_t up_off, uint8_t* __restrict__ hq) {
    constexpr int R = 4;
    __shared__ float red[GU_WAVES][2 * R];
    const int id = threadIdx.x, wave = id >> 6, lane = id & 63, r0 = (int) blockIdx.x * 32, ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* p = (const uint8_t*) grp_ptr[g] + (size_t) (r0 + wave * R) * Raw<TY>::row_bytes(EH);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        Raw<TY> raw[2 * R];
        Act a;
        a.load(x + (size_t) ent_tok[e0] * (EH / 32 * 36), lane);
#pragma unroll
        for (int m = 0; m < R; ++m) {
            raw[m].load(p + m * Raw<TY>::row_bytes(EH), lane);
            raw[R + m].load(p + up_off + m * Raw<TY>::row_bytes(EH), lane);
        }
        Run r[2 * R];
#pragma unroll
        for (int m = 0; m < 2 * R; ++m) r[m] = Run(raw[m]);
        for (int e = e0; e < e1; ++e) {
            if (e > e0) {
                a.load(x + (size_t) ent_tok[e] * (EH / 32 * 36), lane);
                __syncthreads();   // `red` was read
            }
            float v[2 * R];
#pragma unroll
            for (int m = 0; m < 2 * R; ++m) v[m] = dot(r[m], a);
            wave_sum<64, 2 * R>(v, lane);
            if ((lane & 7) == 0) red[wave][lane >> 3] = v[0];
            __syncthreads();
            if (wave == 0) {
                const int i = lane & 31;
                const float gt = red[i >> 2][i & 3], h = gt / (1.0f + expf(-gt)) * red[i >> 2][R + (i & 3)];
                float m = fabsf(h);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, wave_read(m, lane ^ o));
                const float d = m / 127.0f, inv = d > 0.0f ? 1.0f / d : 0.0f;
                if (lane < 32) {
                    uint8_t* b = hq + ((size_t) e * (EF / 32) + (r0 >> 5)) * 36;
                    b[4 + i] = (uint8_t) (int8_t) (int) rintf(h * inv);
                    if (i == 0) *reinterpret_cast<uint32_t*>(b) = (uint32_t) __half_as_ushort(__float2half(d));
                }
            }
        }
        if (g + (int) gridDim.y < ng) __syncthreads();
    }
}

// 32 down rows a wave (four of 512 side by side, 8 deep)
template <int TY>
__global__ void __launch_bounds__(64 * WAVES) expert_down_amd_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                     const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                                                     const int32_t* __restrict__ ent_dst, const uint8_t* __restrict__ hq,
                                                                     size_t down_off, float* __restrict__ out) {
    constexpr int M = 8, LPR = 16, SUB = 4;
    const int id = threadIdx.x, lane = id & 63, r0 = ((int) blockIdx.x * WAVES + (id >> 6)) * M * SUB, sub = lane / LPR, b0 = lane % LPR;
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* p = (const uint8_t*) grp_ptr[g] + down_off + (size_t) (r0 + sub) * Raw<TY>::row_bytes(EF);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        Raw<TY> raw[M];
        Act a;
        a.load(hq + (size_t) e0 * (EF / 32 * 36), b0);
#pragma unroll
        for (int m = 0; m < M; ++m) raw[m].load(p + m * SUB * Raw<TY>::row_bytes(EF), b0);
        Run r[M];
#pragma unroll
        for (int m = 0; m < M; ++m) r[m] = Run(raw[m]);
        for (int e = e0; e < e1; ++e) {
            if (e > e0) a.load(hq + (size_t) e * (EF / 32 * 36), b0);
            float v[M];
#pragma unroll
            for (int m = 0; m < M; ++m) v[m] = dot(r[m], a);
            wave_sum<LPR, M>(v, lane);
            if ((b0 & 1) == 0) out[(size_t) ent_dst[e] * EH + r0 + (b0 >> 1) * SUB + sub] = v[0];
        }
    }
}

bool g_on = true;
}  // namespace

bool mmvq_amd_on() {
    static const bool flag = core::exp_flag("amd_mmvq", 1) != 0;
    return flag && g_on;
}
void mmvq_amd_set(bool on) { g_on = on; }

bool mmvq_amd(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!mmvq_amd_on() || n_out > 16384 || ncols < 1) return false;
    if (type == 145) return launch_shape<145>(w, x, y, n_in, n_out, ncols, (cudaStream_t) stream);
    if (type == 23) return launch_shape<23>(w, x, y, n_in, n_out, ncols, (cudaStream_t) stream);
    if (type == 8 && ncols == 1 && n_in != 512) return false;   // the portable kernel is faster there
    if (type == 8) return launch_shape<8>(w, x, y, n_in, n_out, ncols, (cudaStream_t) stream);
    return false;
}

bool mmvf_amd(const float* x, int64_t ldx, const uint16_t* w0, float* y0, int64_t ldy0, int n0, const uint16_t* w1, float* y1,
              int64_t ldy1, int n1, int64_t n_in, int n_tok, void* stream) {
    if (!mmvq_amd_on() || n_in != 2048 || n0 < 1 || n1 < 0 || n0 + n1 > 16384 || n_tok < 1 || (n_tok > 4 && n0 + n1 < 128) || (ldx & 3) != 0 || ((uintptr_t) x & 15) != 0 ||
        ((uintptr_t) w0 & 15) != 0 || (n1 > 0 && ((uintptr_t) w1 & 15) != 0))
        return false;
    const BfRows a{x, w0, n1 > 0 ? w1 : w0, y0, y1, ldx, ldy0, ldy1, n0, n1};
    const unsigned g = (unsigned) ((n0 + n1 + 4 * WAVES - 1) / (4 * WAVES));
    const cudaStream_t s = (cudaStream_t) stream;
    for (int t = 0; t < n_tok;) {
        const int k = std::min(4, n_tok - t);
        if (k == 4) mmvf_amd_kernel<4><<<g, 64 * WAVES, 0, s>>>(a, t);
        else if (k == 3) mmvf_amd_kernel<3><<<g, 64 * WAVES, 0, s>>>(a, t);
        else if (k == 2) mmvf_amd_kernel<2><<<g, 64 * WAVES, 0, s>>>(a, t);
        else mmvf_amd_kernel<1><<<g, 64 * WAVES, 0, s>>>(a, t);
        t += k;
    }
    return true;
}

bool experts_amd_supported(const NativeExpertLayout& L) {
    return mmvq_amd_on() && (L.gu_type == 145 || L.gu_type == 23) && L.d_type == L.gu_type && L.up_type == L.gu_type && L.n_embd == EH && L.n_ff == EF && !L.gelu &&
           L.swiglu_limit == 0.0f && L.gate_softcap == 0.0f && L.up_softcap == 0.0f && L.relu2_cap == 0.0f;
}
void experts_amd(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                 const int32_t* ent_dst, const int32_t* ent_tok, int64_t grid_groups, const void* x, void* hq, float* out, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    const unsigned gy = (unsigned) grid_groups;
    const auto run = [&](auto ty) {
        constexpr int TY = decltype(ty)::value;
        expert_gu_amd_kernel<TY><<<dim3(EF / 32, gy), 64 * GU_WAVES, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, (const uint8_t*) x, L.up_off, (uint8_t*) hq);
        expert_down_amd_kernel<TY><<<dim3(EH / 128, gy), 64 * WAVES, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, (const uint8_t*) hq, L.down_off, out);
    };
    if (L.gu_type == 23) run(std::integral_constant<int, 23>{});
    else run(std::integral_constant<int, 145>{});
}
}  // namespace basalt::kernels
#endif
