#pragma once

#include <cstdint>

namespace hero::kernels::cpu {

void bf16_rows_dot_multi_avx1(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out);

}
