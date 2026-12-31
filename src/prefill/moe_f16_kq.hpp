#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "hero/prefill/moe_fused.hpp"
#include "hero/prefill/moe_fused_iq.hpp"

namespace hero::prefill::fused::f16kq {

bool covers(int gu_type);

void gate_up(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t n,
             int n_expert, int64_t work_bound, const uint8_t* act, const int32_t* src, uint8_t* out, cudaStream_t s);

bool covers_down(int d_type);

void down(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t n, int n_expert,
          int64_t work_bound, const uint8_t* h, float* dm, cudaStream_t s);

}
