// NVIDIA's CUB, from hipCUB (same interface).
#pragma once
#pragma push_macro("__byte_perm")   // hipCUB defines a function of this name
#undef __byte_perm
#include <hipcub/block/block_merge_sort.hpp>
#pragma pop_macro("__byte_perm")
namespace cub = hipcub;
