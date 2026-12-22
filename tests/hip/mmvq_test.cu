// tests/hip/mmvq_test.cu - mmvq_amd.cu against the portable kernels: the largest difference of any output, in rms of the
// output, on random matrices of the model's shapes, and the time of each.
#include "../../src/kernels/cuda/mmvq_amd.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/native_mmvq.hpp"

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
std::mt19937 rng(7);
cudaStream_t S0;   // these calls refuse the null stream
template <class T> T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc((void**) &d, h.size() * sizeof(T)) != cudaSuccess) { std::printf("no GPU memory\n"); std::exit(1); }
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
float* zeros(size_t n) { return dev(std::vector<float>(n, 0.f)); }
double diff(const float* a, const float* b, size_t n) {
    std::vector<float> x(n), y(n);
    cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost);
    double m = 0, s = 0;
    for (size_t i = 0; i < n; ++i) { m = std::max(m, (double) std::fabs(x[i] - y[i])); s += (double) x[i] * x[i]; }
    return std::isfinite(s) && s > 0 ? m / std::sqrt(s / (double) n) : 1e9;
}
template <class F> double us(F f) {
    usleep(150000);   // the card heats within a second
    for (int i = 0; i < 4; ++i) f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
}
void fill(int type, uint8_t* p, size_t bytes) {   // random codes, sane scales
    for (size_t i = 0; i < bytes; ++i) p[i] = (uint8_t) rng();
    if (type == 145) { for (size_t b = 0; b + 136 <= bytes; b += 136) for (int j = 0; j < 8; ++j) p[b + j] = (uint8_t) (60 + rng() % 12 + (rng() & 128)); }
    else for (size_t b = 0; b + 34 <= bytes; b += 34) { const uint16_t h = (uint16_t) (0x1400 + rng() % 1024); std::memcpy(p + b, &h, 2); }
}
size_t row_bytes(int type, int n) { return type == 145 ? (size_t) n / 256 * 136 : (size_t) n / 32 * 34; }
void* act(int n, int T) {
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) n * T);
    for (float& v : x) v = nd(rng);
    void* q = dev(std::vector<uint8_t>(native_q8_1_bytes(n, T)));
    native_quantize_q8_1(dev(x), q, n, T, S0);
    return q;
}
int report(const char* what, double e, double lim, double a, double b) {
    const bool ok = e < lim && cudaGetLastError() == cudaSuccess;
    std::printf("%s %-34s difference %.1e of the rms, %7.1f us -> %6.1f us\n", ok ? "ok  " : "FAIL", what, e, a, b);
    return !ok;
}
int dense(int type, int n_in, int n_out, int T) {
    std::vector<uint8_t> w(row_bytes(type, n_in) * n_out);
    fill(type, w.data(), w.size());
    uint8_t* W = dev(w);
    void* x = act(n_in, T);
    float *a = zeros((size_t) n_out * T), *b = zeros((size_t) n_out * T);
    const auto run = [&](float* y) { return [=] { native_mmvq(type, W, x, y, n_in, n_out, T, S0); }; };
    mmvq_amd_set(false); const double t0 = us(run(a));
    mmvq_amd_set(true); const double t1 = us(run(b));
    char n[96]; std::snprintf(n, sizeof n, "%s %d x %d, %d token(s)", type == 145 ? "miFP4" : "Q8_0", n_in, n_out, T);
    const int bad = report(n, diff(a, b, (size_t) n_out * T), 1e-5, t0, t1);
    cudaFree(W); cudaFree(x); cudaFree(a); cudaFree(b);
    return bad;
}
int bf16(int n0, int n1, int T) {
    std::normal_distribution<float> nd;
    std::vector<uint16_t> w((size_t) (n0 + n1) * 2048);
    for (auto& v : w) { const float f = nd(rng); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
    std::vector<float> xh((size_t) T * 2048);
    for (float& v : xh) v = nd(rng);
    uint16_t* W = dev(w); float* x = dev(xh);
    const size_t n = (size_t) (n0 + n1) * T;
    float *a = zeros(n), *b = zeros(n);
    const auto run = [&](float* y) { return [=] { bf16_gemv_fp32_mmvf_pair(x, 2048, W, y, n0, n0, W + (size_t) n0 * 2048, y + (size_t) n0 * T, n1, n1, 2048, T, S0); }; };
    mmvq_amd_set(false); const double t0 = us(run(a));
    mmvq_amd_set(true); const double t1 = us(run(b));
    char nm[96]; std::snprintf(nm, sizeof nm, "BF16 2048 x (%d + %d), %d token(s)", n0, n1, T);
    return report(nm, diff(a, b, n), 1e-5, t0, t1);
}
int experts(int T, int distinct) {
    const auto L = native_expert_layout(145, 145, 2048, 512);
    std::vector<uint8_t> w(L.bytes * 64);
    fill(145, w.data(), w.size());
    uint8_t* W = dev(w);
    const int n = 8 * T;
    std::vector<unsigned long long> ptr; std::vector<int32_t> start, dst, tok;
    for (int g = 0; g < distinct; ++g) {   // the entries spread over the groups
        ptr.push_back((unsigned long long) (W + L.bytes * ((g * 7) % 64)));
        start.push_back((int) dst.size());
        for (int e = g; e < n; e += distinct) { dst.push_back(e); tok.push_back(e / 8); }
    }
    start.push_back(n); ptr.resize(n); start.resize(n + 1);
    auto *P = dev(ptr); auto *S = dev(start), *D = dev(dst), *K = dev(tok), *N = dev(std::vector<int32_t>{distinct, n, 0, 0});
    void* x = act(2048, T);
    void* scr = dev(std::vector<uint8_t>(native_expert_scratch_bytes(L, n)));
    float *a = zeros((size_t) n * 2048), *b = zeros((size_t) n * 2048);
    const auto run = [&](float* y) { return [=] { native_expert_grouped(L, P, S, N, D, K, n, n, x, scr, y, S0); }; };
    mmvq_amd_set(false); const double t0 = us(run(a));
    mmvq_amd_set(true); const double t1 = us(run(b));
    char nm[96]; std::snprintf(nm, sizeof nm, "experts, %d token(s), %d distinct", T, distinct);
    // an activation on a rounding boundary may take the next code: the bound is the 8-bit step's
    return report(nm, diff(a, b, (size_t) n * 2048), 2e-2, t0, t1);
}
}  // namespace
int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (cudaStreamCreate(&S0) != cudaSuccess) return 1;
    int bad = 0;
    for (int T : {1, 4}) bad += dense(145, 2048, 8192, T) + dense(145, 2048, 4096, T) + dense(8, 2048, 512, T) + dense(8, 4096, 2048, T) + dense(8, 512, 2048, T) + dense(8, 2048, 32, T);
    bad += dense(145, 2048, 8192, 7) + dense(8, 2048, 512, 2) + dense(8, 2048, 8192, 3);
    bad += bf16(256, 1, 1) + bf16(256, 1, 3) + bf16(256, 1, 4) + bf16(33, 5, 6);
    bad += experts(1, 8) + experts(2, 13) + experts(4, 20);
    std::printf(bad ? "%d FAILED\n" : "all ok\n", bad);
    return bad != 0;
}
