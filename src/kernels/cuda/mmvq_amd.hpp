// src/kernels/cuda/mmvq_amd.hpp - matrix x vector products as the AMD card runs them best (mmvq_amd.cu): miFP4 (type 145) and
// Q8_0 rows on q8_1 activations, and the grouped miFP4 experts. HIP build only.
#pragma once
#include "basalt/kernels/iq_kernels.hpp"

#include <cstdint>

namespace basalt::kernels {

/// Off: the portable kernels run instead (tests/hip/mmvq_test.cu compares them; --exp amd_mmvq=0).
bool mmvq_amd_on();
void mmvq_amd_set(bool on);

/// y[t][r] = row r of `w` . x[t] for `ncols` tokens; false when these kernels do not cover the shape (nothing is launched).
bool mmvq_amd(int type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);

/// BF16 rows of 2048 on f32 activations: y0[t][r] for the n0 rows of w0, then y1[t][r] for the n1 rows of w1 (n1 may be 0);
/// false when the shape is not covered.
bool mmvf_amd(const float* x, int64_t ldx, const uint16_t* w0, float* y0, int64_t ldy0, int n0, const uint16_t* w1, float* y1,
              int64_t ldy1, int n1, int64_t n_in, int n_tok, void* stream);

/// native_expert_grouped with the plain SwiGLU: gate and up rows, the activation's q8_1 blocks into `hq`, then the down rows.
bool experts_amd_supported(const NativeExpertLayout& L);
void experts_amd(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                 const int32_t* ent_dst, const int32_t* ent_tok, int64_t grid_groups, const void* x_q8_1, void* hq, float* out,
                 void* stream);

}  // namespace basalt::kernels
