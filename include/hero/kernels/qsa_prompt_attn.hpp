#pragma once

#include "hero/kernels/qsa_decode_attn.hpp"

#include <cstdint>

namespace hero::kernels {

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream);

bool qsa_hip_wmma_active();

bool qsa_decode_attn_split(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                           void* stream);

void qsa_prompt_attn_set_imma(int on);

bool qsa_prompt_attn_matrix_cores_requested();

}
