#include "common.cuh"
#include "mmq.cuh"

#include "moe_ws.cuh"

#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace hero::prefill::ws::detail {
namespace {

constexpr int DN_ROWS = 2560, DN_K = 640;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill ws: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

namespace q20 {
constexpr int NT = 128, ROWB = 180, NSTEP = DN_K / 128, QB = 144, PIECES = DN_ROWS / NT;

__device__ __forceinline__ uint32_t prmt(const uint32_t a, const uint32_t b, const uint32_t s) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
    return d;
}
__device__ __forceinline__ uint32_t hfma2(const uint32_t a, const uint32_t b, const uint32_t c) {
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}
__device__ __forceinline__ uint32_t hadd2(const uint32_t a, const uint32_t b) {
    uint32_t d;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ float h2sum(const uint32_t h) {
    float f;
    asm("{\n\t.reg .f16 lo, hi;\n\t.reg .f32 a, b;\n\tmov.b32 {lo, hi}, %1;\n\t"
        "cvt.f32.f16 a, lo;\n\tcvt.f32.f16 b, hi;\n\tadd.f32 %0, a, b;\n\t}"
        : "=f"(f) : "r"(h));
    return f;
}
__device__ __forceinline__ float f16_to_f32(const uint32_t bits16) {
    float f;
    asm("{\n\t.reg .b16 h;\n\tcvt.u16.u32 h, %1;\n\tcvt.f32.f16 %0, h;\n\t}" : "=f"(f) : "r"(bits16));
    return f;
}

__device__ __forceinline__ void dec2_h16(const uint32_t x2, uint32_t (&wa)[4], uint32_t (&wb)[4]) {
    constexpr uint32_t H = 0x3C40BC00u;
    const uint32_t x = x2 ^ 0x55555555u;
    const uint32_t m0 = (x << 4) & 0x30303030u, m1 = (x << 2) & 0x30303030u, m2 = x & 0x30303030u, m3 = (x >> 2) & 0x30303030u;
    wa[0] = prmt(H, 0u, m0);
    wa[1] = prmt(H, 0u, m1);
    wa[2] = prmt(H, 0u, m2);
    wa[3] = prmt(H, 0u, m3);
    wb[0] = prmt(H, 0u, m0 >> 16);
    wb[1] = prmt(H, 0u, m1 >> 16);
    wb[2] = prmt(H, 0u, m2 >> 16);
    wb[3] = prmt(H, 0u, m3 >> 16);
}

__device__ __forceinline__ void act_h16(const uint32_t A, const uint32_t B, uint32_t (&a)[4]) {
    const uint32_t P1 = prmt(A, B, 0x5140u) ^ 0x80808080u;
    const uint32_t P2 = prmt(A, B, 0x7362u) ^ 0x80808080u;
    constexpr uint32_t M = 0x64646464u, NEG1152 = 0xE480E480u;
    a[0] = hadd2(prmt(P1, M, 0x4140u), NEG1152);
    a[1] = hadd2(prmt(P1, M, 0x4342u), NEG1152);
    a[2] = hadd2(prmt(P2, M, 0x4140u), NEG1152);
    a[3] = hadd2(prmt(P2, M, 0x4342u), NEG1152);
}

__device__ __forceinline__ float block_sum(const uint32_t (&w)[16], const uint4 a0, const uint4 a1, const uint4 a2,
                                           const uint4 a3) {
    uint32_t p = hfma2(w[0], a0.x, 0u), q = hfma2(w[1], a0.y, 0u);
    p = hfma2(w[2], a0.z, p); q = hfma2(w[3], a0.w, q);
    p = hfma2(w[4], a1.x, p); q = hfma2(w[5], a1.y, q);
    p = hfma2(w[6], a1.z, p); q = hfma2(w[7], a1.w, q);
    p = hfma2(w[8], a2.x, p); q = hfma2(w[9], a2.y, q);
    p = hfma2(w[10], a2.z, p); q = hfma2(w[11], a2.w, q);
    p = hfma2(w[12], a3.x, p); q = hfma2(w[13], a3.y, q);
    p = hfma2(w[14], a3.z, p); q = hfma2(w[15], a3.w, q);
    return h2sum(p) + h2sum(q);
}

template <int TPP>
__global__ void __launch_bounds__(NT, 4) dn_kernel(const Chunk* __restrict__ chunks, const char* __restrict__ w,
                                                   const int64_t* __restrict__ xoff, const int64_t xadd,
                                                   const char* __restrict__ xq, const int total_rows,
                                                   float* __restrict__ dst) {
    constexpr int G = 2, WPR = 9, AQ = TPP * 8, AI = (AQ + NT - 1) / NT;
    static_assert(TPP % G == 0, "");
    __shared__ int wsm[NT * WPR];
    __shared__ __align__(16) uint32_t act_s[TPP][4][16];
    __shared__ __align__(8) float dy_s[4][TPP];
    int r0;
    const Chunk c = cta_work<PIECES, NT>(chunks, r0);
    const char* __restrict__ W = w + xoff[c.j] + xadd + (size_t) r0 * ROWB;
    const int tid = threadIdx.x;
    int woff[WPR];
#pragma unroll
    for (int i = 0; i < WPR; ++i) {
        const int idx = tid + i * NT, r = idx / WPR;
        woff[i] = r * ROWB + 4 * (idx - r * WPR);
    }
    int wpre[WPR];
    uint4 apre[AI];
    float dpre[AI];
    auto load_w = [&](const int st) {
        const char* __restrict__ Ws = W + st * 36;
#pragma unroll
        for (int i = 0; i < WPR; ++i) wpre[i] = __ldg((const int*) (Ws + woff[i]));
    };
    auto store_w = [&]() {
#pragma unroll
        for (int i = 0; i < WPR; ++i) wsm[tid + i * NT] = wpre[i];
    };
    auto load_a = [&](const int st, const int trow0, const int nt) {
#pragma unroll
        for (int i = 0; i < AI; ++i) {
            const int idx = tid + i * NT;
            if (AQ % NT == 0 || idx < AQ) {
                const int t = idx >> 3, m = idx & 7;
                const char* blk = xq + ((size_t) st * total_rows + trow0 + min(t, nt - 1)) * QB;
                apre[i] = __ldg((const uint4*) (blk + 16) + m);
                dpre[i] = __ldg((const float*) blk + (m >> 1));
            }
        }
    };
    auto store_a = [&]() {
#pragma unroll
        for (int i = 0; i < AI; ++i) {
            const int idx = tid + i * NT;
            if (AQ % NT == 0 || idx < AQ) {
                const int t = idx >> 3, m = idx & 7, b = m >> 1, hf = m & 1;
                uint32_t p0[4], p1[4];
                act_h16(apre[i].x, apre[i].y, p0);
                act_h16(apre[i].z, apre[i].w, p1);
                uint4* d = (uint4*) &act_s[t][b][8 * hf];
                d[0] = make_uint4(p0[0], p0[1], p0[2], p0[3]);
                d[1] = make_uint4(p1[0], p1[1], p1[2], p1[3]);
                dy_s[b][t] = dpre[i];
            }
        }
    };

    load_w(0);
    load_a(0, c.row0, min(TPP, c.rows));
    for (int p0 = 0; p0 < c.rows; p0 += TPP) {
        const int nt = min(TPP, c.rows - p0);
        const int trow0 = c.row0 + p0;
        float acc[TPP];
#pragma unroll
        for (int t = 0; t < TPP; ++t) acc[t] = 0.0f;
#pragma unroll 1
        for (int st = 0; st < NSTEP; ++st) {
            __syncthreads();
            store_w();
            store_a();
            __syncthreads();
            if (st + 1 < NSTEP) {
                load_w(st + 1);
                load_a(st + 1, trow0, nt);
            } else if (p0 + TPP < c.rows) {
                load_w(0);
                load_a(0, trow0 + TPP, min(TPP, c.rows - p0 - TPP));
            }

            const uint32_t* cw = (const uint32_t*) (wsm + tid * WPR);
#pragma unroll 1
            for (int b = 0; b < 4; ++b) {
                const int pq = b >> 1, h = b & 1;
                const int base = pq ? 5 + 2 * h : 2 * h, sh = pq ? 0 : 16;
                const uint32_t c0 = cw[base], c1 = cw[base + 1], c2 = cw[min(base + 2, WPR - 1)];
                const float dx = f16_to_f32(pq ? cw[4] >> 16 : cw[0] & 0xFFFFu);
                uint32_t wv[16], wa[4], wb[4];
                dec2_h16(__funnelshift_r(c0, c1, sh), wa, wb);
#pragma unroll
                for (int k = 0; k < 4; ++k) { wv[k] = wa[k]; wv[4 + k] = wb[k]; }
                dec2_h16(__funnelshift_r(c1, c2, sh), wa, wb);
#pragma unroll
                for (int k = 0; k < 4; ++k) { wv[8 + k] = wa[k]; wv[12 + k] = wb[k]; }
#pragma unroll
                for (int t0 = 0; t0 < TPP; t0 += G) {
                    if (t0 < nt) {
                        const float2 d2 = *(const float2*) &dy_s[b][t0];
#pragma unroll
                        for (int t = t0; t < t0 + G; ++t) {
                            const uint4* a4 = (const uint4*) act_s[t][b];
                            const float s = block_sum(wv, a4[0], a4[1], a4[2], a4[3]);
                            acc[t] = __fmaf_rn(__fmul_rn(dx, t == t0 ? d2.x : d2.y), s, acc[t]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TPP; ++t)
            if (t < nt) dst[(size_t) (trow0 + t) * DN_ROWS + r0 + tid] = acc[t];
    }
}
}

namespace nl4 {
constexpr int NB = DN_K / QK4_NL, BB = (int) sizeof(block_iq4_nl), ROWB = NB * BB;
static_assert(NB == 20 && BB == 18 && ROWB == 360, "");

__device__ __forceinline__ void split01(const int v, int& p01, int& p23) {
    asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(p01) : "r"(v));
    asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(p23) : "r"(v));
}

__device__ __forceinline__ void load_tab(uint32_t (&tab)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t v = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) v |= (uint32_t) (uint8_t) kvalues_iq4nl[4 * i + b] << (8 * b);
        tab[i] = v;
    }
}

__device__ __forceinline__ void dec(const int (&q)[4], const uint32_t (&tab)[4], int (&wv)[16]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t q4 = (uint32_t) q[k];
        uint32_t tmp[2];
        const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
            const uint32_t shift = 16 * i;
            const uint32_t low = __byte_perm(tab[0], tab[1], q4 >> shift);
            const uint32_t high = __byte_perm(tab[2], tab[3], q4 >> shift);
            tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
        }
        split2((int) tmp[0], wv[2 * k], wv[2 * (k + 4)]);
        split2((int) tmp[1], wv[2 * k + 1], wv[2 * (k + 4) + 1]);
    }
}

template <int PAR>
__device__ __forceinline__ float load_blk(const int* __restrict__ cw, const int p, int (&q)[4]) {
    const int* c = cw + 9 * p;
    if constexpr (PAR == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) q[k] = (int) __funnelshift_r((uint32_t) c[k], (uint32_t) c[k + 1], 16);
        return __half2float(__ushort_as_half((unsigned short) ((uint32_t) c[0] & 0xFFFFu)));
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) q[k] = c[5 + k];
        return __half2float(__ushort_as_half((unsigned short) ((uint32_t) c[4] >> 16)));
    }
}

template <int NT, int TPP, int SB, int G, int PAR>
__device__ __forceinline__ void blk_compute(const int* __restrict__ cw, const int p, const uint32_t (&tab)[4],
                                            const int (*act_s)[SB][16], const float (*dy_s)[SB], const int nt,
                                            float (&acc)[TPP]) {
    const int b = 2 * p + PAR;
    int wv[16];
    float dx;
    {
        int q[4];
        dx = load_blk<PAR>(cw, p, q);
        dec(q, tab, wv);
    }

#pragma unroll
    for (int t0 = 0; t0 < TPP; t0 += G) {
        if (t0 < nt) {
#pragma unroll
            for (int t = t0; t < t0 + G; ++t) {
                const int4* a4 = (const int4*) act_s[t][b];
                const int4 a0 = a4[0], a1 = a4[1], a2 = a4[2], a3 = a4[3];
                const float dy = dy_s[t][b];
                int s0 = 0;
                s0 = mad2(wv[0], a0.x, s0); s0 = mad2(wv[1], a0.y, s0); s0 = mad2(wv[2], a0.z, s0); s0 = mad2(wv[3], a0.w, s0);
                s0 = mad2(wv[4], a1.x, s0); s0 = mad2(wv[5], a1.y, s0); s0 = mad2(wv[6], a1.z, s0); s0 = mad2(wv[7], a1.w, s0);
                s0 = mad2(wv[8], a2.x, s0); s0 = mad2(wv[9], a2.y, s0); s0 = mad2(wv[10], a2.z, s0); s0 = mad2(wv[11], a2.w, s0);
                s0 = mad2(wv[12], a3.x, s0); s0 = mad2(wv[13], a3.y, s0); s0 = mad2(wv[14], a3.z, s0); s0 = mad2(wv[15], a3.w, s0);
                acc[t] = __fmaf_rn(__fmul_rn(dx, dy), __int2float_rn(s0), acc[t]);
            }
        }
    }
}

template <int NT, int TPP, int SB, int G>
__global__ void __launch_bounds__(NT, 1) dn_kernel(const Chunk* __restrict__ chunks, const char* __restrict__ w,
                                                   const int64_t* __restrict__ xoff, const int64_t xadd,
                                                   const block_q8_1_mmq* __restrict__ xq, const int total_rows,
                                                   float* __restrict__ dst) {
    static_assert((SB == 2 || SB == 4) && NT % 32 == 0 && TPP % G == 0, "");
    constexpr int NW = NT / 32, WPS = 9 * SB / 2, S = WPS | 1, NSTEP = NB / SB, PIECES = DN_ROWS / NT;
    constexpr int KI = (NT + 3 * NW - 1) / (3 * NW);
    constexpr int AW = 9 * SB;
    constexpr int AI = (TPP * AW + NT - 1) / NT;
    using PT = typename std::conditional<SB == 4, int2, int>::type;
    __shared__ int wsm[NT * S];
    __shared__ __align__(16) int act_s[TPP][SB][16];
    __shared__ float dy_s[TPP][SB];
    uint32_t tab[4];
    load_tab(tab);
    int r0;
    const Chunk c = cta_work<PIECES, NT>(chunks, r0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int sub = lane / 9, pc = lane - 9 * sub;
    const int srow0 = 3 * warp + sub;
    const bool sact = sub < 3;
    const char* __restrict__ Wg = w + xoff[c.j] + xadd + (size_t) (r0 + srow0) * ROWB + pc * (int) sizeof(PT);
    int* __restrict__ ws_st = wsm + srow0 * S + pc * (int) (sizeof(PT) / 4);
    PT pre[KI];
    int apre[AI];
    auto load_w = [&](const int st) {
        if (sact) {
            const char* g = Wg + st * (SB * BB);
#pragma unroll
            for (int k = 0; k < KI; ++k)
                if (k < KI - 1 || srow0 + 3 * NW * k < NT) pre[k] = __ldg((const PT*) (g + (size_t) k * 3 * NW * ROWB));
        }
    };
    auto store_w = [&]() {
        if (sact) {
#pragma unroll
            for (int k = 0; k < KI; ++k)
                if (k < KI - 1 || srow0 + 3 * NW * k < NT) {
                    if constexpr (SB == 4) {
                        ws_st[k * 3 * NW * S] = pre[k].x;
                        ws_st[k * 3 * NW * S + 1] = pre[k].y;
                    } else {
                        ws_st[k * 3 * NW * S] = pre[k];
                    }
                }
        }
    };

    auto load_a = [&](const int st, const int trow0, const int nt) {
        const int kb = (st * SB) >> 2, b0 = (st * SB) & 3;
#pragma unroll
        for (int i = 0; i < AI; ++i) {
            const int idx = threadIdx.x + i * NT;
            if (idx < nt * AW) {
                const int t = idx / AW, wd = idx - t * AW;
                const int* blk = (const int*) (xq + (size_t) kb * total_rows + trow0 + t);
                apre[i] = __ldg(blk + (wd < SB ? b0 + wd : 4 + 8 * b0 + (wd - SB)));
            }
        }
    };
    auto store_a = [&](const int nt) {
#pragma unroll
        for (int i = 0; i < AI; ++i) {
            const int idx = threadIdx.x + i * NT;
            if (idx < nt * AW) {
                const int t = idx / AW, wd = idx - t * AW;
                if (wd < SB) {
                    dy_s[t][wd] = __int_as_float(apre[i]);
                } else {
                    const int m = wd - SB, bb = m >> 3, mm = m & 7;
                    int lo, hi;
                    split01(apre[i], lo, hi);
                    *(int2*) &act_s[t][bb][2 * mm] = make_int2(lo, hi);
                }
            }
        }
    };
    load_w(0);
    load_a(0, c.row0, min(TPP, c.rows));
    const int* cw = wsm + threadIdx.x * S;
    for (int p0 = 0; p0 < c.rows; p0 += TPP) {
        const int nt = min(TPP, c.rows - p0);
        const int trow0 = c.row0 + p0;
        float acc[TPP];
#pragma unroll
        for (int t = 0; t < TPP; ++t) acc[t] = 0.0f;
#pragma unroll 1
        for (int st = 0; st < NSTEP; ++st) {
            __syncthreads();
            store_w();
            store_a(nt);
            __syncthreads();
            if (st + 1 < NSTEP) {
                load_w(st + 1);
                load_a(st + 1, trow0, nt);
            } else if (p0 + TPP < c.rows) {
                load_w(0);
                load_a(0, trow0 + TPP, min(TPP, c.rows - p0 - TPP));
            }
#pragma unroll 1
            for (int p = 0; p < SB / 2; ++p) {
                blk_compute<NT, TPP, SB, G, 0>(cw, p, tab, act_s, dy_s, nt, acc);
                blk_compute<NT, TPP, SB, G, 1>(cw, p, tab, act_s, dy_s, nt, acc);
            }
        }
#pragma unroll
        for (int t = 0; t < TPP; ++t)
            if (t < nt) dst[(size_t) (trow0 + t) * DN_ROWS + r0 + threadIdx.x] = acc[t];
    }
}

template <int NT, int TPP, int SB, int G, int PAR>
__device__ __forceinline__ void blk_compute_fast(const int* __restrict__ cw, const int p, const uint32_t (&tab)[4],
                                                 const int (*act_s)[SB][16], const float* __restrict__ dyb, const int nt,
                                                 float (&acc)[TPP]) {
    static_assert(TPP / G == 16 && G == 2, "the switch below: 16 token pairs");
    const int b = 2 * p + PAR;
    int wv[16];
    float dx;
    {
        int q[4];
        dx = load_blk<PAR>(cw, p, q);
        dec(q, tab, wv);
    }

    auto grp = [&](auto K) {
        constexpr int t0 = decltype(K)::value * G;
        const float2 d2 = *(const float2*) &dyb[b * TPP + t0];
#pragma unroll
        for (int t = t0; t < t0 + G; ++t) {
            const int4* a4 = (const int4*) act_s[t][b];
            const int4 a0 = a4[0], a1 = a4[1], a2 = a4[2], a3 = a4[3];
            int s0 = 0;
            s0 = mad2(wv[0], a0.x, s0); s0 = mad2(wv[1], a0.y, s0); s0 = mad2(wv[2], a0.z, s0); s0 = mad2(wv[3], a0.w, s0);
            s0 = mad2(wv[4], a1.x, s0); s0 = mad2(wv[5], a1.y, s0); s0 = mad2(wv[6], a1.z, s0); s0 = mad2(wv[7], a1.w, s0);
            s0 = mad2(wv[8], a2.x, s0); s0 = mad2(wv[9], a2.y, s0); s0 = mad2(wv[10], a2.z, s0); s0 = mad2(wv[11], a2.w, s0);
            s0 = mad2(wv[12], a3.x, s0); s0 = mad2(wv[13], a3.y, s0); s0 = mad2(wv[14], a3.z, s0); s0 = mad2(wv[15], a3.w, s0);
            acc[t] = __fmaf_rn(__fmul_rn(dx, t == t0 ? d2.x : d2.y), __int2float_rn(s0), acc[t]);
        }
    };
    using std::integral_constant;
    switch ((nt + G - 1) / G) {
        case 16: grp(integral_constant<int, 15>{}); [[fallthrough]];
        case 15: grp(integral_constant<int, 14>{}); [[fallthrough]];
        case 14: grp(integral_constant<int, 13>{}); [[fallthrough]];
        case 13: grp(integral_constant<int, 12>{}); [[fallthrough]];
        case 12: grp(integral_constant<int, 11>{}); [[fallthrough]];
        case 11: grp(integral_constant<int, 10>{}); [[fallthrough]];
        case 10: grp(integral_constant<int, 9>{}); [[fallthrough]];
        case 9: grp(integral_constant<int, 8>{}); [[fallthrough]];
        case 8: grp(integral_constant<int, 7>{}); [[fallthrough]];
        case 7: grp(integral_constant<int, 6>{}); [[fallthrough]];
        case 6: grp(integral_constant<int, 5>{}); [[fallthrough]];
        case 5: grp(integral_constant<int, 4>{}); [[fallthrough]];
        case 4: grp(integral_constant<int, 3>{}); [[fallthrough]];
        case 3: grp(integral_constant<int, 2>{}); [[fallthrough]];
        case 2: grp(integral_constant<int, 1>{}); [[fallthrough]];
        case 1: grp(integral_constant<int, 0>{}); [[fallthrough]];
        default: break;
    }
}

template <int NT, int TPP, int SB, int G>
__global__ void __launch_bounds__(NT, 1) dn_kernel_fast(const Chunk* __restrict__ chunks, const char* __restrict__ w,
                                                        const int64_t* __restrict__ xoff, const int64_t xadd,
                                                        const block_q8_1_mmq* __restrict__ xq, const int total_rows,
                                                        float* __restrict__ dst) {
    static_assert((SB == 2 || SB == 4) && NT % 32 == 0 && TPP % G == 0, "");
    constexpr int NW = NT / 32, WPS = 9 * SB / 2, S = WPS | 1, NSTEP = NB / SB, PIECES = DN_ROWS / NT;
    constexpr int KI = (NT + 3 * NW - 1) / (3 * NW);
    constexpr int AW = 9 * SB;
    constexpr int AI = (TPP * AW + NT - 1) / NT;
    using PT = typename std::conditional<SB == 4, int2, int>::type;
    __shared__ int wsm[NT * S];
    __shared__ __align__(16) int act_s[TPP][SB][16];
    __shared__ __align__(8) float dy_s[SB * TPP];
    uint32_t tab[4];
    load_tab(tab);
    int r0;
    const Chunk c = cta_work<PIECES, NT>(chunks, r0);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int sub = lane / 9, pc = lane - 9 * sub;
    const int srow0 = 3 * warp + sub;
    const bool sact = sub < 3;
    const char* __restrict__ Wg = w + xoff[c.j] + xadd + (size_t) (r0 + srow0) * ROWB + pc * (int) sizeof(PT);
    int* __restrict__ ws_st = wsm + srow0 * S + pc * (int) (sizeof(PT) / 4);
    PT pre[KI];
    int apre[AI];
    auto load_w = [&](const int st) {
        if (sact) {
            const char* g = Wg + st * (SB * BB);
#pragma unroll
            for (int k = 0; k < KI; ++k)
                if (k < KI - 1 || srow0 + 3 * NW * k < NT) pre[k] = __ldg((const PT*) (g + (size_t) k * 3 * NW * ROWB));
        }
    };
    auto store_w = [&]() {
        if (sact) {
#pragma unroll
            for (int k = 0; k < KI; ++k)
                if (k < KI - 1 || srow0 + 3 * NW * k < NT) {
                    if constexpr (SB == 4) {
                        ws_st[k * 3 * NW * S] = pre[k].x;
                        ws_st[k * 3 * NW * S + 1] = pre[k].y;
                    } else {
                        ws_st[k * 3 * NW * S] = pre[k];
                    }
                }
        }
    };
    auto load_a = [&](const int st, const int trow0, const int nt) {
        const int kb = (st * SB) >> 2, b0 = (st * SB) & 3;
#pragma unroll
        for (int i = 0; i < AI; ++i) {
            const int idx = threadIdx.x + i * NT;
            if (idx < nt * AW) {
                const int t = idx / AW, wd = idx - t * AW;
                const int* blk = (const int*) (xq + (size_t) kb * total_rows + trow0 + t);
                apre[i] = __ldg(blk + (wd < SB ? b0 + wd : 4 + 8 * b0 + (wd - SB)));
            }
        }
    };
    auto store_a = [&](const int nt) {
#pragma unroll
        for (int i = 0; i < AI; ++i) {
            const int idx = threadIdx.x + i * NT;
            if (idx < nt * AW) {
                const int t = idx / AW, wd = idx - t * AW;
                if (wd < SB) {
                    dy_s[wd * TPP + t] = __int_as_float(apre[i]);
                } else {
                    const int m = wd - SB, bb = m >> 3, mm = m & 7;
                    int lo, hi;
                    split01(apre[i], lo, hi);
                    *(int2*) &act_s[t][bb][2 * mm] = make_int2(lo, hi);
                }
            }
        }
    };
    load_w(0);
    load_a(0, c.row0, min(TPP, c.rows));
    const int* cw = wsm + threadIdx.x * S;
    for (int p0 = 0; p0 < c.rows; p0 += TPP) {
        const int nt = min(TPP, c.rows - p0);
        const int trow0 = c.row0 + p0;
        float acc[TPP];
#pragma unroll
        for (int t = 0; t < TPP; ++t) acc[t] = 0.0f;
#pragma unroll 1
        for (int st = 0; st < NSTEP; ++st) {
            __syncthreads();
            store_w();
            store_a(nt);
            __syncthreads();
            if (st + 1 < NSTEP) {
                load_w(st + 1);
                load_a(st + 1, trow0, nt);
            } else if (p0 + TPP < c.rows) {
                load_w(0);
                load_a(0, trow0 + TPP, min(TPP, c.rows - p0 - TPP));
            }
#pragma unroll 1
            for (int p = 0; p < SB / 2; ++p) {
                blk_compute_fast<NT, TPP, SB, G, 0>(cw, p, tab, act_s, dy_s, nt, acc);
                blk_compute_fast<NT, TPP, SB, G, 1>(cw, p, tab, act_s, dy_s, nt, acc);
            }
        }
#pragma unroll
        for (int t = 0; t < TPP; ++t)
            if (t < nt) dst[(size_t) (trow0 + t) * DN_ROWS + r0 + threadIdx.x] = acc[t];
    }
}
}

}

void dn_q2_0(const Layer& L, double u, cudaStream_t s) {
    if (L.nchunks <= 0) return;
    const unsigned grid = (unsigned) (L.nchunks * q20::PIECES);
    if (u < 5.0) q20::dn_kernel<8><<<grid, q20::NT, 0, s>>>(L.chunks, (const char*) L.w, L.xoff, L.down_off, (const char*) L.hq,
                                                            (int) L.rows, L.dm);
    else q20::dn_kernel<16><<<grid, q20::NT, 0, s>>>(L.chunks, (const char*) L.w, L.xoff, L.down_off, (const char*) L.hq,
                                                     (int) L.rows, L.dm);
    ck(cudaGetLastError(), "down Q2_0");
}

void dn_iq4_nl(const Layer& L, double u, cudaStream_t s, bool fast) {
    if (L.nchunks <= 0) return;
    const char* w = (const char*) L.w;
    const block_q8_1_mmq* x = (const block_q8_1_mmq*) L.hq;
    if (u < 5.0)
        nl4::dn_kernel<128, 8, 4, 2><<<(unsigned) (L.nchunks * (DN_ROWS / 128)), 128, 0, s>>>(L.chunks, w, L.xoff, L.down_off, x,
                                                                                           (int) L.rows, L.dm);
    else if (u < 20.0)
        nl4::dn_kernel<256, 16, 4, 2><<<(unsigned) (L.nchunks * (DN_ROWS / 256)), 256, 0, s>>>(L.chunks, w, L.xoff, L.down_off, x,
                                                                                             (int) L.rows, L.dm);
    else if (fast)
        nl4::dn_kernel_fast<256, 32, 2, 2><<<(unsigned) (L.nchunks * (DN_ROWS / 256)), 256, 0, s>>>(L.chunks, w, L.xoff,
                                                                                                  L.down_off, x,
                                                                                                  (int) L.rows, L.dm);
    else
        nl4::dn_kernel<256, 32, 2, 2><<<(unsigned) (L.nchunks * (DN_ROWS / 256)), 256, 0, s>>>(L.chunks, w, L.xoff, L.down_off, x,
                                                                                             (int) L.rows, L.dm);
    ck(cudaGetLastError(), "down IQ4_NL");
}

}
