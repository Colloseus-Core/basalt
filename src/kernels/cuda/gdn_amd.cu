// src/kernels/cuda/gdn_amd.cu - conv, gates, recurrence, gated norm and the output's q8_1 blocks of a window: a block of 8
// waves a value head.
//
// A wave holds 16 of the head's 128 state columns over all 128 rows (a lane: 8 rows x 4 columns), so every sum over the rows
// stays inside a wave and the recurrence has no barrier.  The arithmetic is dec_gdn_rec_split's and dec_gdn_rec_norm's in
// another order of sums.
#include "gdn_amd.hpp"

#if defined(BASALT_HIP)
#include "basalt/core/diag.hpp"
#include "basalt/hip_compat/wave64.h"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {
using namespace basalt::hip;
constexpr int S = 128, W = 8, NE = 2048;

struct __attribute__((packed, aligned(4))) F3 { float v[3]; };

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float hi16(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ float lo16(uint32_t w) { return __uint_as_float(w << 16); }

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

template <int T>
__global__ void __launch_bounds__(64 * W) gdn_rec_amd_kernel(const DecRecArgs a) {
    __shared__ __align__(16) float ch[3][T][S];   // the head's q, k (normalised) and v channels; then ch[0]: the raw output
    __shared__ float gb[T][2];
    const int id = threadIdx.x, wave = id >> 6, lane = id & 63, head = blockIdx.x, qh = head % a.h_k;
    const int rows = (lane >> 2) * 8, cg = lane & 3, c0 = wave * 16 + cg * 4, own = ((lane >> 4) & 1) + ((lane >> 4) & 2);
    // the state: the window does not write it
    float s[8][4];
    const size_t rs = (size_t) a.h_v * S;
    const float* base = a.state + ((size_t) rows * a.h_v + head) * S + c0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4 q = *reinterpret_cast<const float4*>(base + r * rs);
        s[r][0] = q.x; s[r][1] = q.y; s[r][2] = q.z; s[r][3] = q.w;
    }
    // conv and SiLU: waves 0, 1, 2 the head's q, k and v channels, two a lane
    if (wave < 3) {
        const int c = wave == 0 ? qh * S : wave == 1 ? (a.h_k + qh) * S : (2 * a.h_k + head) * S;
        const float* hist = a.state + (size_t) S * a.h_v * S;
        float y[2][T];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int cc = c + lane + 64 * i;
            const float4 w = *reinterpret_cast<const float4*>(a.conv_w + (size_t) cc * 4);
            const F3 h = *reinterpret_cast<const F3*>(hist + (size_t) cc * 3);
            float x[T + 3];
            x[0] = h.v[0]; x[1] = h.v[1]; x[2] = h.v[2];
#pragma unroll
            for (int t = 0; t < T; ++t) x[3 + t] = a.qkv[(size_t) t * a.C + cc];
#pragma unroll
            for (int t = 0; t < T; ++t) y[i][t] = silu(x[t] * w.x + x[t + 1] * w.y + x[t + 2] * w.z + x[t + 3] * w.w);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float y0 = y[0][t], y1 = y[1][t];
            if (wave < 2) {
                float q[1] = {y0 * y0 + y1 * y1};
                wave_sum<64, 1>(q, lane);
                const float n = rsqrtf(q[0] + a.eps);
                y0 *= n; y1 *= n;
            }
            ch[wave][t][lane] = y0;
            ch[wave][t][lane + 64] = y1;
            if (wave == 2 || head < a.h_k) {
                float* h = a.h + (size_t) t * a.C + c + lane;
                h[0] = y0; h[64] = y1;
            }
        }
    }
    // alpha and beta of token t: wave 7 - t
    if (W - 1 - wave < T) {
        const int t = W - 1 - wave;
        const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * NE);
        const uint4* wa = reinterpret_cast<const uint4*>(a.w_alpha + (size_t) head * NE);
        const uint4* wb = reinterpret_cast<const uint4*>(a.w_beta + (size_t) head * NE);
        float u[2] = {0.0f, 0.0f};
#pragma unroll
        for (int q = 0; q < NE / 512; ++q) {
            const int j = lane + 64 * q;
            const float4 xa = xt[2 * j], xb = xt[2 * j + 1];
            const uint4 w = wa[j], z = wb[j];
            u[0] += lo16(w.x) * xa.x + hi16(w.x) * xa.y + lo16(w.y) * xa.z + hi16(w.y) * xa.w + lo16(w.z) * xb.x + hi16(w.z) * xb.y +
                    lo16(w.w) * xb.z + hi16(w.w) * xb.w;
            u[1] += lo16(z.x) * xa.x + hi16(z.x) * xa.y + lo16(z.y) * xa.z + hi16(z.y) * xa.w + lo16(z.z) * xb.x + hi16(z.z) * xb.y +
                    lo16(z.w) * xb.z + hi16(z.w) * xb.w;
        }
        wave_sum<64, 2>(u, lane);   // lanes 0..31 alpha's, the others beta's
        if ((lane & 31) == 0) {
            if (lane == 0) {
                const float g = u[0] + a.dt[head], al = (g > 20.0f ? g : log1pf(expf(g))) * a.ssm_a[head];
                gb[t][0] = al;
                a.gate[(size_t) t * a.h_v + head] = al;
            } else {
                const float be = 1.0f / (1.0f + expf(-u[0]));
                gb[t][1] = be;
                a.beta[(size_t) t * a.h_v + head] = be;
            }
        }
    }
    __syncthreads();
    // the recurrence
    const int col = c0 + own;
    float oc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float g = expf(gb[t][0]), be = gb[t][1];
        float k[8], q[8];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float4 ka = *reinterpret_cast<const float4*>(&ch[1][t][rows + 4 * i]), qa = *reinterpret_cast<const float4*>(&ch[0][t][rows + 4 * i]);
            k[4 * i] = ka.x; k[4 * i + 1] = ka.y; k[4 * i + 2] = ka.z; k[4 * i + 3] = ka.w;
            q[4 * i] = qa.x; q[4 * i + 1] = qa.y; q[4 * i + 2] = qa.z; q[4 * i + 3] = qa.w;
        }
        float v[4], d[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            v[c] = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) v[c] = fmaf(s[r][c], k[r], v[c]);
        }
        col_spread((ch[2][t][col] - g * col_sum(v, lane)) * be, lane, d);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            v[c] = 0.0f;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                s[r][c] = fmaf(g, s[r][c], k[r] * d[c]);
                v[c] = fmaf(s[r][c], q[r], v[c]);
            }
        }
        oc[t] = col_sum(v, lane) * 0.08838834764831845f;   // 1 / sqrt(128)
    }
    if (T == 1 && a.single_in_place) {   // the state after the row, where it was read
        float* sb = const_cast<float*>(base);
#pragma unroll
        for (int r = 0; r < 8; ++r) *reinterpret_cast<float4*>(sb + r * rs) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    }
    __syncthreads();   // ch[0] was read
    if (((lane >> 2) & 3) == 0)
#pragma unroll
        for (int t = 0; t < T; ++t) ch[0][t][col] = oc[t];
    __syncthreads();
    // the gated RMS norm and the q8_1 blocks: a wave a token
    if (wave >= T) return;
    const int t = wave;
    const float o0 = ch[0][t][lane], o1 = ch[0][t][lane + 64];
    float ss[1] = {o0 * o0 + o1 * o1};
    wave_sum<64, 1>(ss, lane);
    const float scale = rsqrtf(ss[0] / (float) S + a.eps);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = lane + 64 * i;
        const size_t at = (size_t) t * a.h_v * S + head * S + c;
        const float z = a.z[at], act = a.gate_act == GdnGate::Silu ? silu(z) : 1.0f / (1.0f + expf(-z));
        const float y = (i ? o1 : o0) * scale * a.gamma[c] * act;
        float m = fabsf(y), sum[1] = {y};
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, wave_read(m, lane ^ o));
        wave_sum<32, 1>(sum, lane);
        const float d = q8_1_finite(m / 127.0f);
        uint8_t* b = static_cast<uint8_t*>(a.yq) + (at >> 5) * 36;
        const float q = m == 0.0f ? 0.0f : fminf(fmaxf(roundf(y / d), -127.0f), 127.0f);
        b[4 + (lane & 31)] = (uint8_t) (int8_t) (int) q;
        if ((lane & 31) == 0) *reinterpret_cast<half2*>(b) = q8_1_ds(d, sum[0]);
    }
}
}  // namespace

bool gdn_rec_amd_supported(const DecRecArgs& a, int n) {
    return n >= 1 && n <= W && a.n_embd == NE && a.nk == 0 && a.tree_parent == nullptr && a.stamps == nullptr && a.qkv_out == nullptr &&
           a.state_out == nullptr && a.y == nullptr && a.y16 == nullptr && a.h_k > 0 && a.h_v % a.h_k == 0;
}
void gdn_rec_amd(const DecRecArgs& a, int n, void* stream) {
    const auto go = [&](auto k) { k<<<(unsigned) a.h_v, 64 * W, 0, (cudaStream_t) stream>>>(a); };
    switch (n) {
        case 1: go(gdn_rec_amd_kernel<1>); break;
        case 2: go(gdn_rec_amd_kernel<2>); break;
        case 3: go(gdn_rec_amd_kernel<3>); break;
        case 4: go(gdn_rec_amd_kernel<4>); break;
        case 5: go(gdn_rec_amd_kernel<5>); break;
        case 6: go(gdn_rec_amd_kernel<6>); break;
        case 7: go(gdn_rec_amd_kernel<7>); break;
        default: go(gdn_rec_amd_kernel<8>); break;
    }
}
}  // namespace basalt::kernels
#endif
