// src/models/qwen4exp/kernels/hc8_amd.cu - the hyper-connection read on 8-bit copies (hc8_gr.cu has the arithmetic) in
// whole waves of 64 lanes.  A block works on one token, so a token's bits do not depend on the window's width.
//
//   prep : R' = R + bo * 2 sigmoid(inj_prev / hc) into R_out, rs, and xn = R' * w_norm * rs as f16 (16 KiB a token).
//   down : a block of 4 waves takes ROWS rows of [q_down; q_inject] over all the columns: lo and inj_out.
//   up   : a wave takes ND output columns.  A row of q_up (256 values) is 16 lanes' loads, the 4 streams' rows of a column the
//          wave's 64.  No shared memory and no barrier.
//
// prep exists for the cache: without it every block of `down` reads the token's R, w_norm and bo (72 KiB), all at once from
// the same L2 channels, and that costs more than the 2 MiB of weights.
#include "hc8_amd.hpp"

#if defined(BASALT_HIP)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "basalt/hip_compat/wave64.h"

namespace basalt::kernels {
namespace {
using namespace basalt::hip;

constexpr int N = 2048, HC = 4, D = N * HC, ROWS = 5, WAVES = 4, ND = 8;

__device__ __forceinline__ float b8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float h2f(uint32_t h) { return __half2float(__ushort_as_half((uint16_t) h)); }
__device__ __forceinline__ uint32_t f2h2(float a, float b) {
    return (uint32_t) __half_as_ushort(__float2half(a)) | (uint32_t) __half_as_ushort(__float2half(b)) << 16;
}
__device__ __forceinline__ float dot4(uint32_t w, const float4& x, float d) {
    d = fmaf(b8(w, 0), x.x, d);
    d = fmaf(b8(w, 1), x.y, d);
    d = fmaf(b8(w, 2), x.z, d);
    return fmaf(b8(w, 3), x.w, d);
}
// 4 codes on 4 f16 values
__device__ __forceinline__ float dot4h(uint32_t w, uint32_t x0, uint32_t x1, float d) {
    d = fmaf(b8(w, 0), h2f(x0), d);
    d = fmaf(b8(w, 1), h2f(x0 >> 16), d);
    d = fmaf(b8(w, 2), h2f(x1), d);
    return fmaf(b8(w, 3), h2f(x1 >> 16), d);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// one block a stream and token; a lane has 8 columns, as 2 runs of 4
template <bool APPLY>
__global__ void __launch_bounds__(64 * WAVES) hc8_prep_amd_kernel(Hc8AmdArgs p) {
    __shared__ float red[WAVES];
    const int t = blockIdx.y, c = blockIdx.x, id = threadIdx.x, lane = id & 63;
    float4 v[2], wn[2], b[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int cn = 4 * id + 1024 * i;
        v[i] = *reinterpret_cast<const float4*>(p.R[t] + c * N + cn);
        wn[i] = *reinterpret_cast<const float4*>(p.w_norm + c * N + cn);
        if (APPLY) b[i] = *reinterpret_cast<const float4*>(p.bo[t] + cn);
    }
    float wt = 0.0f, sq[1] = {0.0f};
    if (APPLY) wt = 2.0f * sigm(p.inj_prev[t][c] * 0.25f);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (APPLY) {
            v[i].x = fmaf(b[i].x, wt, v[i].x); v[i].y = fmaf(b[i].y, wt, v[i].y);
            v[i].z = fmaf(b[i].z, wt, v[i].z); v[i].w = fmaf(b[i].w, wt, v[i].w);
            *reinterpret_cast<float4*>(p.R_out[t] + c * N + 4 * id + 1024 * i) = v[i];
        }
        sq[0] = fmaf(v[i].x, v[i].x, sq[0]); sq[0] = fmaf(v[i].y, v[i].y, sq[0]);
        sq[0] = fmaf(v[i].z, v[i].z, sq[0]); sq[0] = fmaf(v[i].w, v[i].w, sq[0]);
    }
    wave_sum<64, 1>(sq, lane);
    if (lane == 0) red[id >> 6] = sq[0];
    __syncthreads();
    const float rs = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / N) + p.eps);
    if (id == 0) p.rs[t][c] = rs;
#pragma unroll
    for (int i = 0; i < 2; ++i)
        *reinterpret_cast<uint2*>(p.xn[t] + c * N + 4 * id + 1024 * i) =
            make_uint2(f2h2(v[i].x * wn[i].x * rs, v[i].y * wn[i].y * rs), f2h2(v[i].z * wn[i].z * rs, v[i].w * wn[i].w * rs));
}

__global__ void __launch_bounds__(64 * WAVES) hc8_down_amd_kernel(Hc8AmdArgs p) {
    constexpr int SETS = D / (64 * WAVES * 8);   // runs of 8 columns a lane has, 512 apart
    __shared__ float red[WAVES][8];
    const int t = blockIdx.y, grp = blockIdx.x, nrows = p.lr + p.ninj;
    const int id = threadIdx.x, wave = id >> 6, lane = id & 63;
    const int8_t* q[ROWS];
    const uint16_t* s[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int k = min(grp * ROWS + r, nrows - 1);
        const bool dn = k < p.lr;
        q[r] = (dn ? p.qd : p.qi) + (size_t) (dn ? k : k - p.lr) * D;
        s[r] = (dn ? p.sd : p.si) + (size_t) (dn ? k : k - p.lr) * (dn ? p.sd_row : p.si_row);
    }
    uint4 x[SETS];
    uint2 w[SETS][ROWS];
    uint16_t sc[SETS][ROWS];
#pragma unroll
    for (int i = 0; i < SETS; ++i) {
        // a row is 8 KiB, one turn of the 32 memory channels: blocks in step would all read the same few, so each starts elsewhere
        const int col = ((wave * SETS + ((i + grp) & (SETS - 1))) * 512) + lane * 8;
        x[i] = *reinterpret_cast<const uint4*>(p.xn[t] + col);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            w[i][r] = *reinterpret_cast<const uint2*>(q[r] + col);
            sc[i][r] = s[r][col >> 5];
        }
    }
    float acc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] = 0.0f;
        if (r < ROWS) {
#pragma unroll
            for (int i = 0; i < SETS; ++i)
                acc[r] = fmaf(h2f(sc[i][r]), dot4h(w[i][r].y, x[i].z, x[i].w, dot4h(w[i][r].x, x[i].x, x[i].y, 0.0f)), acc[r]);
        }
    }
    wave_sum<64, 8>(acc, lane);   // lane l: row l / 8
    if ((lane & 7) == 0) red[wave][lane >> 3] = acc[0];
    __syncthreads();
    const int k = grp * ROWS + id;
    if (id >= ROWS || k >= nrows) return;
    const float v = red[0][id] + red[1][id] + red[2][id] + red[3][id];
    if (k < p.lr) {
        const float x4 = v * 0.25f;
        p.lo[t][k] = x4 * sigm(x4);
    } else {
        p.inj_out[t][k - p.lr] = v;
    }
}

__global__ void __launch_bounds__(64) hc8_up_amd_kernel(Hc8AmdArgs p) {
    const int t = blockIdx.y, d0 = blockIdx.x * ND, lane = threadIdx.x, c = lane >> 4, k = lane & 15;
    const int turn = blockIdx.x >> 2;   // a row is one channel's 256 bytes: the waves read their rows in different orders
    const int d = d0 + (((k >> 1) + turn) & (ND - 1));   // the column this lane ends with (wave_sum of ND values over 16 lanes)
    // everything is loaded before the first use
    uint4 w[ND];
    uint16_t sc[ND];
    float4 l[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) l[j] = reinterpret_cast<const float4*>(p.lo[t] + 16 * k)[j];
    const uint16_t xn = p.xn[t][c * N + d];
#pragma unroll
    for (int j = 0; j < ND; ++j) {
        const size_t row = (size_t) c * N + d0 + ((j + turn) & (ND - 1));
        w[j] = reinterpret_cast<const uint4*>(p.qu + row * 256)[k];
        sc[j] = p.su[row * p.su_row + (k >> 1)];
    }
    float g[ND];
#pragma unroll
    for (int j = 0; j < ND; ++j) {
        float v = dot4(w[j].x, l[0], 0.0f);
        v = dot4(w[j].y, l[1], v);
        v = dot4(w[j].z, l[2], v);
        v = dot4(w[j].w, l[3], v);
        g[j] = h2f(sc[j]) * v;
    }
    wave_sum<16, ND>(g, lane);
    float m = h2f(xn) * sigm(g[0]);
    m += wave_read(m, lane ^ 16);
    m += wave_read(m, lane ^ 32);
    if (lane < 16 && (k & 1) == 0) p.mixed[t][d] = m * 0.25f;
}
}  // namespace

void hc8_amd_launch(const Hc8AmdArgs& p, int T, void* stream, int which) {
    cudaStream_t st = (cudaStream_t) stream;
    const unsigned nt = (unsigned) T;
    if (which & 1) (p.apply ? hc8_prep_amd_kernel<true> : hc8_prep_amd_kernel<false>)<<<dim3(HC, nt), 64 * WAVES, 0, st>>>(p);
    if (which & 2) hc8_down_amd_kernel<<<dim3((unsigned) ((p.lr + p.ninj + ROWS - 1) / ROWS), nt), 64 * WAVES, 0, st>>>(p);
    if (which & 4) hc8_up_amd_kernel<<<dim3(N / ND, nt), 64, 0, st>>>(p);
}
}  // namespace basalt::kernels
#endif
