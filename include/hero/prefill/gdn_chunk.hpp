#pragma once

#include <cstdint>

namespace hero::prefill {

bool gdn_chunk_available();

void gdn_chunk_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc,
                          int64_t T, void* stream);

}
