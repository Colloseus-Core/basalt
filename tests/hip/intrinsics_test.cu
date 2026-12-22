// tests/hip/intrinsics_test.cu - hip_compat/intrinsics.h against the definition of each CUDA intrinsic.
//   intrinsics_test --host    the byte SIMD, on the CPU
//   intrinsics_test           that, then the cross-lane operations on GPU 0, blocks of 32, 64 and 256 threads
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

namespace {
constexpr int kOps = 15, kBlocks = 3;

uint32_t value(uint32_t block, uint32_t t) { return (block * 7919u + t) * 2654435761u; }

__global__ void lanes(uint32_t* out) {
    const uint32_t t = threadIdx.x, lane = t & 31u, all = 0xffffffffu;
    const uint32_t v = (blockIdx.x * 7919u + t) * 2654435761u;
    uint32_t* o = out + (blockIdx.x * blockDim.x + t) * kOps;
    o[0] = __shfl_sync(all, v, (int) ((lane * 5u + 3u) & 31u));
    o[1] = __shfl_xor_sync(all, v, 16);
    o[2] = __shfl_down_sync(all, v, 3);
    o[3] = __shfl_up_sync(all, v, 3);
    o[4] = __ballot_sync(all, (int) (v & 1u));
    o[5] = (uint32_t) __any_sync(all, (int) (t == 37u));
    o[6] = (uint32_t) __all_sync(all, (int) (t != 37u));
    o[7] = __reduce_add_sync(all, v);
    o[8] = __reduce_max_sync(all, v);
    o[9] = (uint32_t) __dp4a((int) v, (int) (v ^ 0x80ff7f01u), 5);
    const float4 f = __shfl_xor_sync(all, make_float4((float) t, 1.f, 2.f, (float) lane), 1);
    o[10] = (uint32_t) f.x * 256u + (uint32_t) f.w;
    const uint32_t v2 = v * 31u + 17u, sel = v >> 9;
    o[11] = __byte_perm(v, v2, sel);
    const int2 q = ::basalt::hip::iq4nl_lookup(v);
    o[12] = (uint32_t) q.x;
    o[13] = (uint32_t) q.y;
    o[14] = ::basalt::hip::prmt(v, v2, sel);
}

int host() {
    int bad = 0;
    uint32_t s = 1;
    auto next = [&] { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    for (int n = 0; n < 2000000; ++n) {
        uint32_t a = next(), b = next();
        if (n & 1) b = (b & 0x00ff00ffu) | (a & 0xff00ff00u);   // equal bytes too
        uint32_t add = 0, sub = 0, ne = 0, ss = 0;
        for (int i = 0; i < 32; i += 8) {
            const uint32_t x = a >> i & 255u, y = b >> i & 255u;
            int d = (int) (int8_t) x - (int) (int8_t) y;
            d = d > 127 ? 127 : d < -128 ? -128 : d;
            add |= ((x + y) & 255u) << i;
            sub |= ((x - y) & 255u) << i;
            ne |= (x != y ? 255u : 0u) << i;
            ss |= ((uint32_t) d & 255u) << i;
        }
        bad += __vadd4(a, b) != add || __vsub4(a, b) != sub || __vcmpne4(a, b) != ne || __vsubss4(a, b) != ss;
    }
    std::printf("host byte SIMD: %d mismatches\n", bad);
    return bad;
}

int gpu(uint32_t threads) {
    const size_t n = (size_t) threads * kBlocks * kOps;
    uint32_t* d = nullptr;
    std::vector<uint32_t> h(n);
    if (cudaMalloc(&d, n * 4) != cudaSuccess) return std::printf("no GPU memory\n"), 1;
    lanes<<<kBlocks, threads>>>(d);
    const auto e = cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
    cudaFree(d);
    if (e != cudaSuccess) return std::printf("launch: %s\n", cudaGetErrorString(e)), 1;
    int bad[kOps] = {}, total = 0;
    for (uint32_t b = 0; b < kBlocks; ++b)
        for (uint32_t t = 0; t < threads; ++t) {
            const uint32_t w = t & ~31u, l = t & 31u, v = value(b, t);
            uint32_t r[kOps] = {value(b, w + ((l * 5 + 3) & 31)), value(b, w + (l ^ 16)), value(b, l + 3 < 32 ? t + 3 : t),
                                value(b, l >= 3 ? t - 3 : t), 0, w == 32, w != 32, 0, 0, 5, (t ^ 1) * 256 + (l ^ 1)};
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t x = value(b, w + i);
                r[4] |= (x & 1u) << i;
                r[7] += x;
                r[8] = x > r[8] ? x : r[8];
            }
            const uint32_t y = v ^ 0x80ff7f01u;
            for (int i = 0; i < 32; i += 8) r[9] += (uint32_t) ((int) (int8_t) (v >> i) * (int) (int8_t) (y >> i));
            constexpr int8_t nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
            const uint64_t two = (uint64_t) (v * 31u + 17u) << 32 | v;
            for (int i = 0; i < 4; ++i) {
                const uint32_t n = v >> 9 >> (4 * i) & 15u, x = (uint32_t) (two >> (8 * (n & 7u))) & 255u;
                r[11] |= x << (8 * i);
                r[12] |= (uint32_t) (uint8_t) nl[v >> (8 * i) & 15u] << (8 * i);
                r[13] |= (uint32_t) (uint8_t) nl[v >> (8 * i + 4) & 15u] << (8 * i);
                r[14] |= (n & 8u ? (x & 128u ? 255u : 0u) : x) << (8 * i);
            }
            for (int k = 0; k < kOps; ++k) bad[k] += h[((size_t) b * threads + t) * kOps + k] != r[k];
        }
    std::printf("gpu, %3u threads:", threads);
    for (int k = 0; k < kOps; ++k) std::printf(" %d", bad[k]), total += bad[k];
    std::printf("  (mismatches per operation)\n");
    return total;
}
}  // namespace

int main(int argc, char** argv) {
    int bad = host();
    if (argc < 2 || std::strcmp(argv[1], "--host") != 0)
        for (uint32_t t : {32u, 64u, 256u}) bad += gpu(t);
    std::printf("%s\n", bad ? "FAILED" : "OK");
    return bad != 0;
}
