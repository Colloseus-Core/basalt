// src/models/qwen4exp/kernels/hc8_amd.hpp - hc8_gr.cu's two kernels as the AMD card runs them best (hc8_amd.cu).
#pragma once
#include <cstdint>

namespace basalt::kernels {

constexpr int kHc8AmdT = 8;   // tokens a launch takes
constexpr int kHc8AmdXn = 8192;
struct Hc8AmdArgs {
    const float* R[kHc8AmdT];
    float* R_out[kHc8AmdT];
    const float* bo[kHc8AmdT];
    const float* inj_prev[kHc8AmdT];
    float* lo[kHc8AmdT];
    float* rs[kHc8AmdT];
    float* inj_out[kHc8AmdT];
    float* mixed[kHc8AmdT];
    uint16_t* xn[kHc8AmdT];   // scratch: the token's normalised streams as f16 (kHc8AmdXn values)
    const float* w_norm;
    const int8_t *qd, *qu, *qi;
    const uint16_t *sd, *su, *si;
    int sd_row, su_row, si_row;
    int lr, ninj;
    bool apply;
    float eps;
};
/// 4 streams of 2048 values, lr 256.
inline bool hc8_amd_supported(int n, int hc, int lr) { return hc == 4 && lr == 256 && n == 2048; }
/// Tokens 0 .. T - 1 of `p`: rs and R_out, then lo and inj_out, then mixed. `which`: 1 prep, 2 down, 4 up.
void hc8_amd_launch(const Hc8AmdArgs& p, int T, void* stream, int which = 7);

}  // namespace basalt::kernels
