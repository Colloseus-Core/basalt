// tests/hip/fmt_test.cu - IQ4_XS and miFP4 in the same MI50 kernels (mmvq_amd.cu): IQ4_XS checked against the portable
// kernels, then both timed.  A round warms the clocks up, then runs the two formats in the order ABBA or BAAB; half the
// rounds swap the buffers that hold the two formats, so neither keeps the better place in memory.  Medians of ROUNDS rounds.
#include "../../src/kernels/cuda/mmvq_amd.hpp"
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
void fill(int type, uint8_t* p, size_t bytes) {   // random codes, sane scales
    for (size_t i = 0; i < bytes; ++i) p[i] = (uint8_t) rng();
    for (size_t b = 0; b + 136 <= bytes; b += 136)
        if (type == 145) for (int j = 0; j < 8; ++j) p[b + j] = (uint8_t) (60 + rng() % 12 + (rng() & 128));
        else { const uint16_t h = (uint16_t) (0x0c00 + rng() % 1024); std::memcpy(p + b, &h, 2); }
}
void* act(int n, int T) {
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) n * T);
    for (float& v : x) v = nd(rng);
    void* q = dev(std::vector<uint8_t>(native_q8_1_bytes(n, T)));
    native_quantize_q8_1(dev(x), q, n, T, S0);
    return q;
}
constexpr int ROUNDS = 12, REPS = 25;
template <class F> double once(F f) {
    for (int i = 0; i < 3; ++i) f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < REPS; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / REPS;
}
// f[0] = IQ4_XS, f[1] = miFP4
template <class F, class X> int race(const char* what, F f, const float* a, const float* b, size_t n, double lim, X done) {
    mmvq_amd_set(false); f(23, 0, (float*) a)(); mmvq_amd_set(true); f(23, 0, (float*) b)();
    cudaDeviceSynchronize();
    const double e = diff(a, b, n);
    const bool ok = e < lim && cudaGetLastError() == cudaSuccess;
    std::vector<double> t[2], q;
    for (int r = 0; r < ROUNDS; ++r) {
        const int first = r & 1, swap = (r >> 1) & 1;
        if ((r & 1) == 0) usleep(60000);
        const auto t0 = std::chrono::steady_clock::now();   // 4 ms of work first: an idle card starts at a low clock
        while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(4)) once(f(first ? 145 : 23, swap, (float*) b));
        double v[2] = {0, 0};
        for (int k = 0; k < 4; ++k) { const int w = (k == 1 || k == 2) ? !first : first; v[w] += once(f(w ? 145 : 23, swap, (float*) b)) / 2; }
        for (int w = 0; w < 2; ++w) t[w].push_back(v[w]);
        q.push_back(v[0] / v[1]);
    }
    for (auto* v : {&t[0], &t[1], &q}) std::sort(v->begin(), v->end());
    std::printf("%s %-32s IQ4_XS %7.2f us   miFP4 %7.2f us   miFP4 %+5.1f %% faster (rounds %+.1f to %+.1f)   IQ4_XS check %.1e\n",
                ok ? "ok  " : "FAIL", what, t[0][ROUNDS / 2], t[1][ROUNDS / 2], 100 * (q[ROUNDS / 2] - 1), 100 * (q[1] - 1),
                100 * (q[ROUNDS - 2] - 1), e);
    done();
    return !ok;
}
int dense(int n_in, int n_out, int T) {
    std::vector<uint8_t> w[2] = {std::vector<uint8_t>((size_t) n_in / 256 * 136 * n_out), std::vector<uint8_t>((size_t) n_in / 256 * 136 * n_out)};
    fill(23, w[0].data(), w[0].size()); fill(145, w[1].data(), w[1].size());
    uint8_t *A = dev(w[0]), *B = dev(w[1]);   // A holds IQ4_XS, B miFP4; C and D the other way round
    uint8_t *C = dev(w[1]), *D = dev(w[0]);
    void* x = act(n_in, T);
    float *a = zeros((size_t) n_out * T), *b = zeros((size_t) n_out * T);
    char n[96]; std::snprintf(n, sizeof n, "dense %d x %d, %d token(s)", n_in, n_out, T);
    return race(n, [=](int ty, int sw, float* y) { return [=] { native_mmvq(ty, ty == 23 ? (sw ? D : A) : (sw ? C : B), x, y, n_in, n_out, T, S0); }; }, a, b, (size_t) n_out * T, 1e-5, [&] { cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(D); });
}
int experts(int T, int distinct) {
    const NativeExpertLayout L0 = native_expert_layout(23, 23, 2048, 512), L1 = native_expert_layout(145, 145, 2048, 512);
    if (L0.bytes != L1.bytes) return 1;
    std::vector<uint8_t> w[2] = {std::vector<uint8_t>(L0.bytes * 64), std::vector<uint8_t>(L0.bytes * 64)};
    fill(23, w[0].data(), w[0].size()); fill(145, w[1].data(), w[1].size());
    uint8_t* W[4] = {dev(w[0]), dev(w[1]), dev(w[1]), dev(w[0])};   // IQ4_XS, miFP4, miFP4, IQ4_XS
    const int n = 8 * T;
    std::vector<unsigned long long> ptr[4]; std::vector<int32_t> start, dst, tok;
    for (int g = 0; g < distinct; ++g) {
        for (int k = 0; k < 4; ++k) ptr[k].push_back((unsigned long long) (W[k] + L0.bytes * ((g * 7) % 64)));
        start.push_back((int) dst.size());
        for (int e = g; e < n; e += distinct) { dst.push_back(e); tok.push_back(e / 8); }
    }
    start.push_back(n); for (auto& v : ptr) v.resize(n); start.resize(n + 1);
    auto *P0 = dev(ptr[0]), *P1 = dev(ptr[1]), *P2 = dev(ptr[2]), *P3 = dev(ptr[3]);
    auto *S = dev(start), *D = dev(dst), *K = dev(tok), *N = dev(std::vector<int32_t>{distinct, n, 0, 0});
    void* x = act(2048, T);
    void* scr = dev(std::vector<uint8_t>(native_expert_scratch_bytes(L0, n)));
    float *a = zeros((size_t) n * 2048), *b = zeros((size_t) n * 2048);
    char nm[96]; std::snprintf(nm, sizeof nm, "experts, %d token(s), %d distinct", T, distinct);
    return race(nm, [=](int ty, int sw, float* y) { return [=] { native_expert_grouped(ty == 23 ? L0 : L1, ty == 23 ? (sw ? P3 : P0) : (sw ? P2 : P1), S, N, D, K, n, n, x, scr, y, S0); }; },
                a, b, (size_t) n * 2048, 2e-2, [&] { for (uint8_t* p : W) cudaFree(p); });
}
}  // namespace
int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (cudaStreamCreate(&S0) != cudaSuccess) return 1;
    int bad = 0;
    for (int T : {1, 2, 3, 4}) bad += dense(2048, 8192, T) + dense(2048, 4096, T);
    bad += experts(1, 8) + experts(2, 13) + experts(3, 17) + experts(4, 20);
    std::printf(bad ? "%d FAILED\n" : "all ok\n", bad);
    return bad != 0;
}
