#pragma once

#include <cstdint>

namespace hero::kernels {

void dequant_s2(const uint8_t* codes, const float* scales, float* out, int64_t n_blocks);

}
