// tests/kernels/native_mifp4_parity.cu - the miFP4 matrix-vector kernels against a double-precision reference.
//   native_mifp4_parity                                       random blocks (every scale and code)
//   native_mifp4_parity BLOCKS.bin VALUES.f32 N_IN N_OUT      a real tensor and its values as the quantizer reads them
// The reference reads back the activations the GPU quantized, so only the weights' decode and the sums are measured.
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <vector>

namespace bk = basalt::kernels;
namespace {
void ok(cudaError_t e) {
    if (e != cudaSuccess) { std::printf("CUDA: %s\n", cudaGetErrorString(e)); std::exit(2); }
}
struct Act { half2 ds; int8_t qs[32]; };

int check(const std::vector<uint8_t>& w, const std::vector<float>& v, int n_in, int n_out, int ncols, cudaStream_t s) {
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> x((size_t) n_in * ncols), y((size_t) n_out * ncols), y1(n_out);
    for (float& f : x) f = g(rng);
    const size_t qb = bk::native_q8_1_bytes(n_in, ncols);
    std::vector<uint8_t> q(qb);
    void *dw, *dq;
    float *dx, *dy;
    ok(cudaMalloc(&dw, w.size()));
    ok(cudaMalloc(&dq, qb));
    ok(cudaMalloc(&dx, x.size() * 4));
    ok(cudaMalloc(&dy, y.size() * 4));
    ok(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    ok(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    bk::native_quantize_q8_1(dx, dq, n_in, ncols, s);
    bk::native_mmvq(bk::kNativeMiFP4, dw, dq, dy, n_in, n_out, ncols, s);
    ok(cudaStreamSynchronize(s));
    ok(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    ok(cudaMemcpy(q.data(), dq, qb, cudaMemcpyDeviceToHost));
    const Act* a = (const Act*) q.data();
    double worst = 0;
    int bits = 0;
    for (int c = 0; c < ncols; ++c) {
        for (int r = 0; r < n_out; ++r) {
            double sum = 0, mag = 0;
            for (int i = 0; i < n_in; ++i) {
                const Act& b = a[(size_t) c * (n_in / 32) + i / 32];
                const double t = (double) v[(size_t) r * n_in + i] * __half2float(b.ds.x) * b.qs[i % 32];
                sum += t;
                mag += std::fabs(t);
            }
            const double e = std::fabs(y[(size_t) c * n_out + r] - sum) / (mag + 1e-30);
            worst = e > worst || std::isnan(e) ? e : worst;
        }
        // a column alone gives the same bits as in the batch
        bk::native_mmvq(bk::kNativeMiFP4, dw, (const uint8_t*) dq + (size_t) c * (n_in / 32) * sizeof(Act), dy, n_in, n_out, 1, s);
        ok(cudaStreamSynchronize(s));
        ok(cudaMemcpy(y1.data(), dy, y1.size() * 4, cudaMemcpyDeviceToHost));
        bits += std::memcmp(y1.data(), y.data() + (size_t) c * n_out, y1.size() * 4) != 0;
    }
    cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(dy);
    const bool good = worst < 1e-6 && bits == 0;
    std::printf("%s %5d x %5d, %d columns: error %.1e of the summed magnitudes, %d columns differ alone\n",
                good ? "ok  " : "FAIL", n_in, n_out, ncols, worst, bits);
    return !good;
}
template <typename T>
std::vector<T> read(const char* p) {
    std::ifstream f(p, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
    std::vector<T> out(b.size() / sizeof(T));
    std::memcpy(out.data(), b.data(), out.size() * sizeof(T));
    return out;
}
}  // namespace

int main(int argc, char** argv) {
    cudaStream_t s;
    ok(cudaStreamCreate(&s));
    int bad = 0;
    if (argc == 5) {
        const auto w = read<uint8_t>(argv[1]);
        const auto v = read<float>(argv[2]);
        const int n_in = std::atoi(argv[3]), n_out = std::atoi(argv[4]);
        if (n_in <= 0 || n_out <= 0 || w.size() != (size_t) n_in * n_out / 256 * 136 || v.size() != (size_t) n_in * n_out)
            return std::printf("the files do not hold this shape\n"), 2;
        for (int c : {1, 3, 8}) bad += check(w, v, n_in, n_out, c, s);
    } else {
        static const int table[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        std::mt19937 rng(1);
        const int shapes[][2] = {{256, 7}, {512, 64}, {2048, 512}, {4096, 33}};
        for (const auto& d : shapes) {
            const int n = d[0], m = d[1];
            std::vector<uint8_t> w((size_t) n * m / 256 * 136);
            for (auto& b : w) b = (uint8_t) rng();
            std::vector<float> v((size_t) n * m);
            for (size_t i = 0; i < v.size(); ++i) {
                const uint8_t* b = w.data() + i / 256 * 136;
                const int k = i % 256, e = b[k / 32], j = k % 32, q = b[8 + k / 32 * 16 + j % 16] >> (j / 16 * 4) & 15;
                const double sc = (e & 127) ? std::exp2((e & 127) / 4.0 - 24.0) : 0.0;
                v[i] = (float) ((e & 128 ? -sc : sc) * table[q]);
            }
            for (int c : {1, 2, 8, 11}) bad += check(w, v, n, m, c, s);
        }
    }
    std::printf("%s\n", bad ? "FAILED" : "OK");
    return bad != 0;
}
