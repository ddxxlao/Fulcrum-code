#pragma once

#include <cstdint>

namespace hero::kernels {

void route_prior_top10(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                       int n_tok, void* stream);

}
