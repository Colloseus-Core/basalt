// tests/hip/gdn_test.cu - gdn_amd.cu against dec_gdn_rec_split + dec_gdn_rec_norm on random inputs: every output, and the time.
#include "../../src/kernels/cuda/gdn_amd.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace basalt::kernels;
namespace {
std::mt19937 rng(3);
template <class T> T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc((void**) &d, h.size() * sizeof(T)) != cudaSuccess) std::exit(1);
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
std::vector<float> rnd(size_t n, float s) { std::normal_distribution<float> d(0, s); std::vector<float> v(n); for (float& x : v) x = d(rng); return v; }
std::vector<uint16_t> bf(size_t n, float s) { auto f = rnd(n, s); std::vector<uint16_t> v(n); for (size_t i = 0; i < n; ++i) { uint32_t u; std::memcpy(&u, &f[i], 4); v[i] = (uint16_t) (u >> 16); } return v; }
double diff(const std::vector<float>& x, const std::vector<float>& y) {
    double m = 0, s = 0;
    for (size_t i = 0; i < x.size(); ++i) { m = std::max(m, (double) std::fabs(x[i] - y[i])); s += (double) x[i] * x[i]; }
    return std::isfinite(s) && std::isfinite(m) && s > 0 ? m / std::sqrt(s / x.size()) : 1e9;
}
std::vector<float> host(const float* p, size_t n) { std::vector<float> v(n); cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost); return v; }
float h2f(uint16_t h) { const int e = (h >> 10) & 31; const float m = (float) (h & 1023) / 1024.f; const float v = e ? std::ldexp(1.f + m, e - 15) : std::ldexp(m, -14); return h & 0x8000 ? -v : v; }
std::vector<float> q8(const void* p, size_t n) {
    std::vector<uint8_t> b(n / 32 * 36); cudaMemcpy(b.data(), p, b.size(), cudaMemcpyDeviceToHost);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) { const uint8_t* q = &b[i / 32 * 36]; uint16_t d; std::memcpy(&d, q, 2); v[i] = h2f(d) * (float) (int8_t) q[4 + i % 32]; }
    return v;
}
std::vector<float> sums(const void* p, size_t n) {
    std::vector<uint8_t> b(n / 32 * 36); cudaMemcpy(b.data(), p, b.size(), cudaMemcpyDeviceToHost);
    std::vector<float> v(n / 32);
    for (size_t i = 0; i < v.size(); ++i) { uint16_t d; std::memcpy(&d, &b[i * 36 + 2], 2); v[i] = h2f(d); }
    return v;
}
template <class F> double us(cudaStream_t s, F f) {
    usleep(150000);
    for (int i = 0; i < 4; ++i) f();
    cudaStreamSynchronize(s);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) f();
    cudaStreamSynchronize(s);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
}
}  // namespace
int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    cudaStream_t s; cudaStreamCreate(&s);
    constexpr int S = 128, HK = 16, HV = 32, N = 2048, TM = 8, C = (2 * HK + HV) * S;
    DecRecArgs a;
    a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = 1e-6f;
    const size_t ns = (size_t) S * HV * S + (size_t) C * 3;
    const auto st = rnd(ns, 0.3f);
    a.qkv = dev(rnd((size_t) TM * C, 1)); a.conv_w = dev(rnd((size_t) C * 4, 0.5f)); a.x = dev(rnd((size_t) TM * N, 1));
    a.w_alpha = dev(bf((size_t) HV * N, 0.02f)); a.w_beta = dev(bf((size_t) HV * N, 0.02f));
    a.dt = dev(rnd(HV, 1)); { auto v = rnd(HV, 0.3f); for (float& x : v) x = -std::fabs(x) - 0.05f; a.ssm_a = dev(v); }
    a.z = dev(rnd((size_t) TM * HV * S, 1)); a.gamma = dev(rnd(S, 1));
    int bad = 0;
    for (int T : {1, 2, 3, 4, 7}) {
        std::vector<float> r[2][6]; double t[2];
        for (int k = 0; k < 2; ++k) {
            DecRecArgs b = a;
            float* state = dev(st); b.state = state;
            float *h = dev(std::vector<float>((size_t) TM * C)), *g = dev(std::vector<float>((size_t) TM * HV)), *be = dev(std::vector<float>((size_t) TM * HV));
            b.h = h; b.gate = g; b.beta = be; b.o = dev(std::vector<float>((size_t) TM * HV * S)); b.yq = dev(std::vector<uint8_t>((size_t) TM * HV * S / 32 * 36));
            const auto run = [&] { if (k) gdn_rec_amd(b, T, s); else { dec_gdn_rec_split(b, T, s); dec_gdn_rec_norm(b, T, s); } };
            if (k && !gdn_rec_amd_supported(b, T)) { std::printf("unsupported\n"); return 1; }
            t[k] = us(s, run);
            b.single_in_place = T == 1; run(); cudaStreamSynchronize(s);
            r[k][0] = host(h, (size_t) T * C); r[k][1] = host(g, (size_t) T * HV); r[k][2] = host(be, (size_t) T * HV);
            r[k][3] = q8(b.yq, (size_t) T * HV * S); r[k][4] = sums(b.yq, (size_t) T * HV * S); r[k][5] = host(state, ns);
        }
        const char* nm[6] = {"h", "alpha", "beta", "sortie", "sommes", "etat"}; const double lim[6] = {1e-4, 1e-4, 1e-4, 3e-2, 1e-2, 1e-4};
        bool ok = true; char line[256]; int p = 0;
        for (int i = 0; i < 6; ++i) { const double d = diff(r[0][i], r[1][i]); ok &= d < lim[i]; p += std::snprintf(line + p, sizeof line - p, " %s %.0e", nm[i], d); }
        std::printf("%s T=%d:%s   %.1f us -> %.1f us\n", ok ? "ok  " : "FAIL", T, line, t[0], t[1]); bad += !ok;
    }
    std::printf(bad ? "%d FAILED\n" : "all ok\n", bad);
    return bad != 0;
}
