// src/kernels/cuda/gdn_amd.hpp - the gated recurrence of a window in one launch, for the AMD card (gdn_amd.cu). HIP build only.
#pragma once
#include "basalt/kernels/gdn_window.hpp"

namespace basalt::kernels {
/// The call dec_gdn_rec_split + dec_gdn_rec_norm would serve (z ready before it): one sequence, at most 8 rows, no tree.
bool gdn_rec_amd_supported(const DecRecArgs& a, int n_tok);
void gdn_rec_amd(const DecRecArgs& a, int n_tok, void* stream);
}  // namespace basalt::kernels
