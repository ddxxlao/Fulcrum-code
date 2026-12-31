#pragma once

#include "hero/prefill/moe_ws.hpp"

#include <cuda_runtime.h>

namespace hero::prefill::ws::detail {

__device__ __forceinline__ void split2(const int v, int& lo02, int& hi13) {
    asm("prmt.b32 %0, %1, 0, 0xA280;" : "=r"(lo02) : "r"(v));
    asm("prmt.b32 %0, %1, 0, 0xB391;" : "=r"(hi13) : "r"(v));
}
__device__ __forceinline__ int mad2(const int w, const int a, int c) {
    asm("{\n\t.reg .s16 al, ah, bl, bh;\n\t"
        "mov.b32 {al, ah}, %1;\n\tmov.b32 {bl, bh}, %2;\n\t"
        "mad.wide.s16 %0, al, bl, %0;\n\tmad.wide.s16 %0, ah, bh, %0;\n\t}"
        : "+r"(c) : "r"(w), "r"(a));
    return c;
}

constexpr int kMagicI = 0x4B400000;
constexpr float kMagicF = 12582912.0f;

template <int PIECES, int ROWS>
__device__ __forceinline__ Chunk cta_work(const Chunk* __restrict__ chunks, int& r0) {
    r0 = (int) (blockIdx.x % PIECES) * ROWS;
    const int4 c = __ldg((const int4*) chunks + blockIdx.x / PIECES);
    return Chunk{c.x, c.y, c.z, c.w};
}

void gu_iq2_xxs(const Layer& L, double u, cudaStream_t s);
void gu_iq2_xs(const Layer& L, double u, cudaStream_t s);
void gu_iq2_s(const Layer& L, double u, cudaStream_t s);
void gu_iq3_xxs(const Layer& L, double u, cudaStream_t s);
void gu_iq3_s(const Layer& L, double u, cudaStream_t s);
void dn_q2_0(const Layer& L, double u, cudaStream_t s);

void dn_iq4_nl(const Layer& L, double u, cudaStream_t s, bool fast);

}
