#pragma once

#include <cstdint>

namespace hero::kernels {

void s2_gemv(const uint16_t* x, const uint8_t* codes, const float* scales, float* y, int64_t n_in,
             int64_t n_out);

}
