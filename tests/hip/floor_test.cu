// tests/hip/floor_test.cu - what the MI50 charges for a launch and for the parts of a small kernel
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <vector>
template <int B> struct Arg { float* o; const float4* x; int n; char pad[B]; };
template <int B> __global__ void k_empty(Arg<B> a) { if (a.n == 12345) a.o[0] = 1; }
template <int B> __global__ void k_one(Arg<B> a) { a.o[blockIdx.x * 64 + threadIdx.x] = a.x[blockIdx.x * 64 + threadIdx.x].x; }
// each lane sums R float4 loads, `chain` of them dependent round trips
template <int R> __global__ void k_read(Arg<16> a) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x, tot = gridDim.x * blockDim.x;
    float4 v[R];
    for (int i = 0; i < R; ++i) v[i] = a.x[(id + (size_t) i * tot) % a.n];
    float s = 0; for (int i = 0; i < R; ++i) s += v[i].x + v[i].y + v[i].z + v[i].w;
    a.o[id] = s;
}
__global__ void k_barrier(Arg<16> a) { __shared__ float r[256]; r[threadIdx.x] = a.x[threadIdx.x].x; __syncthreads(); if (threadIdx.x < 4) a.o[blockIdx.x * 4 + threadIdx.x] = r[threadIdx.x * 64]; }
template <class F> void us(const char* n, F f) {
    for (int i = 0; i < 4; ++i) f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 400; ++i) f();
    cudaDeviceSynchronize();
    std::printf("%-44s %6.2f us\n", n, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 400);
}
int main() {
    float* o; float4* x; const int n = 4 << 20;
    cudaMalloc((void**) &o, 64 << 20); cudaMalloc((void**) &x, (size_t) n * 16); cudaMemset(x, 0, (size_t) n * 16);
    Arg<16> a{o, x, n}; Arg<600> b{o, x, n}; Arg<3000> c{o, x, n};
    us("vide, args 40 o", [&] { k_empty<16><<<1, 64>>>(a); });
    us("vide, args 600 o", [&] { k_empty<600><<<1, 64>>>(b); });
    us("vide, args 3 Ko", [&] { k_empty<3000><<<1, 64>>>(c); });
    us("vide, 256 groupes de 64", [&] { k_empty<16><<<256, 64>>>(a); });
    us("vide, 2048 groupes de 64", [&] { k_empty<16><<<2048, 64>>>(a); });
    us("vide, 512 groupes de 256 (2048 vagues)", [&] { k_empty<16><<<512, 256>>>(a); });
    us("vide, 4096 groupes de 64", [&] { k_empty<16><<<4096, 64>>>(a); });
    us("vide, 1024 groupes de 256", [&] { k_empty<16><<<1024, 256>>>(a); });
    us("vide, 52 groupes de 256", [&] { k_empty<16><<<52, 256>>>(a); });
    us("1 lecture + 1 ecriture, 240 groupes", [&] { k_one<16><<<240, 64>>>(a); });
    us("1 lecture + barriere, 52x256", [&] { k_barrier<<<52, 256>>>(a); });
    us("8 lectures 16 o/voie, 240 vagues (2 Mo)", [&] { k_read<8><<<240, 64>>>(a); });
    us("32 lectures 16 o/voie, 240 vagues (8 Mo)", [&] { k_read<32><<<240, 64>>>(a); });
    us("8 lectures 16 o/voie, 960 vagues (8 Mo)", [&] { k_read<8><<<960, 64>>>(a); });
    return 0;
}
