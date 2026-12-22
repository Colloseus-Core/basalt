// tests/hip/hc8_test.cu - the hyper-connection read's AMD kernels (hc8_amd.cu) against the portable ones (hc8_gr.cu): the
// largest relative difference of every output over random matrices, and the time of each pair.
#include "../../src/models/qwen4exp/kernels/hc8_gr.cu"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <vector>
#include <unistd.h>

using namespace basalt::kernels;

namespace {
constexpr int N = 2048, H = 4, LR = 256, D = N * H;
template <class T> T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc((void**) &d, h.size() * sizeof(T)) != cudaSuccess) { std::printf("no GPU memory\n"); std::exit(1); }
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
double diff(const float* a, const float* b, size_t n) {
    std::vector<float> x(n), y(n);
    cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost);
    double m = 0, s = 0;
    for (size_t i = 0; i < n; ++i) { m = std::max(m, (double) std::fabs(x[i] - y[i])); s += (double) x[i] * x[i]; }
    return std::isfinite(s) && s > 0 ? m / std::sqrt(s / (double) n) : 1e9;
}
template <class F> double us(F f) {   // per call, over a queue of them
    usleep(150000);   // the card heats within a second
    for (int i = 0; i < 4; ++i) f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
}
template <int T> int run(bool apply, bool inject) {
    std::mt19937 g(T * 2 + apply);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto f32 = [&](size_t n, float s, float m = 0.f) { std::vector<float> v(n); for (float& x : v) x = m + s * nd(g); return v; };
    auto i8 = [&](size_t n) { std::vector<int8_t> v(n); for (auto& x : v) x = (int8_t) std::clamp(40.f * nd(g), -127.f, 127.f); return v; };
    auto sc = [&](size_t n) { std::vector<uint16_t> v(n); for (auto& x : v) x = (uint16_t) (0x1000 + (g() & 0x3ff)); return v; };
    Hc8Gr a{};
    a.w_norm = dev(f32(D, .1f, 1.f)); a.qd = dev(i8((size_t) LR * D)); a.sd = dev(sc((size_t) LR * D / 32)); a.qu = dev(i8((size_t) D * LR));
    a.su = dev(sc((size_t) D * LR / 32)); a.qi = dev(i8(H * D)); a.si = dev(sc(H * D / 32));
    a.sd_row = D / 32; a.su_row = LR / 32; a.si_row = D / 32;
    a.T = T; a.n = N; a.hc = H; a.lr = LR; a.ninj = inject ? H : 0; a.apply = apply; a.eps = 1e-6f;
    Hc8AmdArgs b{};
    b.w_norm = a.w_norm; b.qd = a.qd; b.sd = a.sd; b.qu = a.qu; b.su = a.su; b.qi = a.qi; b.si = a.si;
    b.sd_row = a.sd_row; b.su_row = a.su_row; b.si_row = a.si_row; b.lr = LR; b.ninj = a.ninj; b.apply = apply; b.eps = a.eps;
    for (int t = 0; t < T; ++t) {
        const auto z = [&](size_t n) { return dev(std::vector<float>(n, 0.f)); };
        a.R[t] = b.R[t] = dev(f32(D, 2.f)); a.bo[t] = b.bo[t] = dev(f32(N, .5f)); a.inj_prev[t] = b.inj_prev[t] = dev(f32(H, 3.f));
        a.R_out[t] = z(D); a.lo[t] = z(LR); a.rs[t] = z(H); a.inj_out[t] = z(H); a.mixed[t] = z(N);
        b.R_out[t] = z(D); b.lo[t] = z(LR); b.rs[t] = z(H); b.inj_out[t] = z(H); b.mixed[t] = z(N);
        b.xn[t] = dev(std::vector<uint16_t>(kHc8AmdXn));
    }
    const unsigned rows = (unsigned) ((LR + a.ninj + DOWN_ROWS - 1) / DOWN_ROWS);
    const double old_us = us([&] { launch_down<T>(a, rows, 1, nullptr); hc8_up_kernel<T><<<dim3(N / 8), UP_THREADS>>>(a); });
    const double new_us = us([&] { hc8_amd_launch(b, T, nullptr); });
    const double prep_us = us([&] { hc8_amd_launch(b, T, nullptr, 1); });
    const double up_us = us([&] { hc8_amd_launch(b, T, nullptr, 4); });
    double e = 0;
    for (int t = 0; t < T; ++t) {
        e = std::max({e, diff(a.lo[t], b.lo[t], LR), diff(a.rs[t], b.rs[t], H), diff(a.mixed[t], b.mixed[t], N)});
        if (apply) e = std::max(e, diff(a.R_out[t], b.R_out[t], D));
        if (inject) e = std::max(e, diff(a.inj_out[t], b.inj_out[t], H));
    }
    const bool ok = e < 2e-3 && cudaGetLastError() == cudaSuccess;
    std::printf("%s  %d token(s), write %d, inject %d: difference %.1e of the rms, %.1f us -> %.1f us (prep %.1f, up %.1f)\n", ok ? "ok  " : "FAIL", T, apply, inject, e, old_us, new_us, prep_us, up_us);
    return ok ? 0 : 1;
}
}  // namespace
int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const int bad = run<1>(true, true) + run<1>(false, false) + run<2>(true, true) + run<4>(true, true) + run<4>(true, false) + run<7>(false, true);
    std::printf(bad ? "%d FAILED\n" : "all ok\n", bad);
    return bad != 0;
}
