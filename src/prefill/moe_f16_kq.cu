#include "moe_f16_kq.hpp"

#include "moe_f16_common.cuh"

#include "ggml.h"

#include <algorithm>

namespace hero::prefill::fused::f16kq {
namespace {

using namespace f16;

constexpr int T_Q4_K = GGML_TYPE_Q4_K, T_Q5_K = GGML_TYPE_Q5_K;
constexpr int GU_NS = 2560 / 64, D_NS = 640 / 64;
constexpr int FEAT = 64;

__device__ __forceinline__ uint32_t header_byte(const uint4& h, uint32_t i) {
    const uint32_t word = i < 4 ? h.x : i < 8 ? h.y : i < 12 ? h.z : h.w;
    return (word >> (8U * (i & 3U))) & 0xFFU;
}

__device__ __forceinline__ uint32_t gather_bit(uint32_t w, int s) { return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U; }

__device__ __forceinline__ uint32_t spread_high_bits(uint32_t bits) { return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U; }

constexpr uint32_t HALF_MAGIC = 0x64646464U;

__device__ __forceinline__ void codes_to_halves(uint32_t codes, __half2 magic, __half2 scale2, __half2 bias2, __half2& lo,
                                                __half2& hi) {
#if HERO_F16_DEVICE
    const uint32_t p0 = __builtin_amdgcn_perm(codes, HALF_MAGIC, 0x01050004U);
    const uint32_t p1 = __builtin_amdgcn_perm(codes, HALF_MAGIC, 0x03070206U);
    lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
    hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
#else
    (void) codes; (void) magic; (void) scale2; (void) bias2; lo = hi = __half2{};
#endif
}

template <int WT, int BN>
__global__ void __launch_bounds__(THREADS) gate_up_kernel(const Batch b, const NativeGeom geo, const int32_t* __restrict__ ts,
                                                          const int2* __restrict__ tiles, const int32_t* __restrict__ off,
                                                          const uint8_t* __restrict__ act, const int32_t* __restrict__ src,
                                                          uint8_t* __restrict__ out) {
#if HERO_F16_DEVICE
    constexpr bool Q5K = WT == T_Q5_K;
    constexpr int BLOCK_CHUNKS = Q5K ? 11 : 9;
    constexpr int CODE_CHUNK = Q5K ? 3 : 1;

    constexpr int CODE_BYTES = ROWS * 2 * 16;
    constexpr int HIGH_BYTES = Q5K ? 2 * ROWS * 4 : 0;
    constexpr int SCALE_BYTES = 2 * ROWS * 4;
    constexpr int STAGE_BYTES = CODE_BYTES + HIGH_BYTES + SCALE_BYTES + ActStage<BN>::BYTES;
    static_assert(GU_EPI_BYTES <= STAGE_BYTES, "the epilogue fits the stage");
    __shared__ __attribute__((aligned(16))) uint8_t lds[STAGE_BYTES];
    __shared__ int srow[BN];
    auto* s_codes = reinterpret_cast<uint4*>(lds);
    auto* s_high = reinterpret_cast<uint32_t*>(lds + CODE_BYTES);
    auto* s_scale = reinterpret_cast<uint32_t*>(lds + CODE_BYTES + HIGH_BYTES);
    auto* s_act = reinterpret_cast<uint4*>(lds + CODE_BYTES + HIGH_BYTES + SCALE_BYTES);

    const int tid = threadIdx.x, wave = tid >> 5, sub_lane = tid & 15;
    const int f_c = tid & 1;
    const auto swizzle = [](int row, int c) { return row * 2 + (c ^ ((row >> 2) & 1)); };
    const __half2 magic = __floats2half2_rn(-1024.0f, -1024.0f);

    int fb, e, row0, nrows;
    if (!work_item<BN, GU_NFB>(b, ts, tiles, off, blockIdx.x, fb, e, row0, nrows)) return;
    const int live_tiles = (nrows + 15) / 16;
    const uint8_t* blob = b.blob[e - b.e0];
    if (tid < BN) srow[tid] = tid < nrows ? src[row0 + tid] : -1;
    __syncthreads();

    const uint8_t* f_ptr = blob + ((tid >> 1) >= FEAT ? geo.up_off : 0) + (size_t) (fb * FEAT + ((tid >> 1) & (FEAT - 1))) * geo.gu_row;
    uint4 f_header = make_uint4(0u, 0u, 0u, 0u), f_codes, f_qh[2] = {};
    uint4 code_cache[4];
    uint32_t f_high = 0;
    int f_sb32 = 0;
    ActStage<BN> as;
    as.init(act, GU_ACT_LD, srow, tid);

    const auto fetch_stage = [&](int s) {
        const int kb0 = 2 * s;
        const uint4* blk = reinterpret_cast<const uint4*>(f_ptr) + (kb0 / 8) * BLOCK_CHUNKS;
        if (kb0 % 8 == 0) {
            f_header = blk[0];
#pragma unroll
            for (int group = 0; group < 4; ++group) code_cache[group] = blk[CODE_CHUNK + group * 2 + f_c];
            if constexpr (Q5K) {
                f_qh[0] = blk[1];
                f_qh[1] = blk[2];
            }
        }
        const int sb32 = (kb0 % 8) + f_c;
        {
            const int group = sb32 / 2;
            const uint32_t low = 0u - (group & 1u), high = 0u - ((group >> 1u) & 1u);
            const auto select = [](uint32_t a, uint32_t bb, uint32_t mask) {
                uint32_t value;
                asm("v_cndmask_b32_e64 %0, %1, %2, %3" : "=v"(value) : "v"(a), "v"(bb), "s"(mask));
                return value;
            };
            const uint4 &c0 = code_cache[0], &c1 = code_cache[1], &c2 = code_cache[2], &c3 = code_cache[3];
            f_codes = make_uint4(select(select(c0.x, c1.x, low), select(c2.x, c3.x, low), high),
                                 select(select(c0.y, c1.y, low), select(c2.y, c3.y, low), high),
                                 select(select(c0.z, c1.z, low), select(c2.z, c3.z, low), high),
                                 select(select(c0.w, c1.w, low), select(c2.w, c3.w, low), high));
        }
        f_sb32 = sb32;
        if constexpr (Q5K) {
            const uint32_t qh[8] = {f_qh[0].x, f_qh[0].y, f_qh[0].z, f_qh[0].w, f_qh[1].x, f_qh[1].y, f_qh[1].z, f_qh[1].w};
            uint32_t hb = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) hb |= gather_bit(qh[i], sb32) << (4 * i);
            f_high = hb;
        }
        as.fetch(s);
    };

    const auto commit_stage = [&]() {
        const int row = tid >> 1;
        s_codes[swizzle(row, f_c)] = f_codes;
        if constexpr (Q5K) s_high[f_c * ROWS + row] = f_high;
        const int sb32 = f_sb32;
        uint32_t sc, mn;
        if (sb32 < 4) {
            sc = header_byte(f_header, 4 + sb32) & 0x3FU;
            mn = header_byte(f_header, 8 + sb32) & 0x3FU;
        } else {
            sc = (header_byte(f_header, 8 + sb32) & 0x0FU) | ((header_byte(f_header, sb32) >> 6U) << 4U);
            mn = (header_byte(f_header, 8 + sb32) >> 4U) | ((header_byte(f_header, 4 + sb32) >> 6U) << 4U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, f_header.x);
        const float scale = __low2float(dm) * (float) sc, offset = __high2float(dm) * (float) mn;
        s_scale[f_c * ROWS + row] = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, -offset));
        as.commit(s_act);
    };

    v8f acc[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) acc[j] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const auto compute_stage = [&]() {
        const int row = wave * 16 + sub_lane;
        const uint4 raw0 = s_codes[swizzle(row, 0)], raw1 = s_codes[swizzle(row, 1)];
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const __half2 sb = __builtin_bit_cast(__half2, s_scale[kb * ROWS + row]);
            const __half2 scale2 = __low2half2(sb), bias2 = __high2half2(sb);

            const unsigned shift = 4U * (unsigned) kb;
            const uint32_t words[8] = {raw0.x, raw0.y, raw0.z, raw0.w, raw1.x, raw1.y, raw1.z, raw1.w};
            const uint32_t hb = Q5K ? s_high[kb * ROWS + row] : 0U;
            __half2 h[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t nib = (words[i] >> shift) & 0x0F0F0F0FU;
                if constexpr (Q5K) nib |= spread_high_bits((hb >> (4 * i)) & 0xFU);
                codes_to_halves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
            }
            v16h a_lo, a_hi;
            __builtin_memcpy(&a_lo, &h[0], 32);
            __builtin_memcpy(&a_hi, &h[8], 32);
            mma_tiles<BN>(acc, a_lo, a_hi, s_act, kb, sub_lane, live_tiles);
        }
    };

    fetch_stage(0);
    for (int s = 0; s < GU_NS; ++s) {
        commit_stage();
        __syncthreads();
        if (s + 1 < GU_NS) fetch_stage(s + 1);
        compute_stage();
        __syncthreads();
    }
    gu_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, out);
#else
    (void) b; (void) geo; (void) ts; (void) tiles; (void) off; (void) act; (void) src; (void) out;
    __builtin_trap();
#endif
}

template <int BN>
__global__ void __launch_bounds__(THREADS) down_kernel(const Batch b, const NativeGeom geo, const int32_t* __restrict__ ts,
                                                       const int2* __restrict__ tiles, const int32_t* __restrict__ off,
                                                       const uint8_t* __restrict__ h, float* __restrict__ dm) {
#if HERO_F16_DEVICE
    constexpr int CODE_BYTES = ROWS * 2 * 16, HIGH_BYTES = 2 * ROWS * 4, SCALE_BYTES = 2 * ROWS * 4;
    constexpr int STAGE_BYTES = CODE_BYTES + HIGH_BYTES + SCALE_BYTES + ActStage<BN>::BYTES;
    static_assert(D_EPI_BYTES <= STAGE_BYTES, "the epilogue fits the stage");
    __shared__ __attribute__((aligned(16))) uint8_t lds[STAGE_BYTES];
    __shared__ int srow[BN];
    auto* s_codes = reinterpret_cast<uint4*>(lds);
    auto* s_high = reinterpret_cast<uint32_t*>(lds + CODE_BYTES);
    auto* s_scale = reinterpret_cast<uint32_t*>(lds + CODE_BYTES + HIGH_BYTES);
    auto* s_act = reinterpret_cast<uint4*>(lds + CODE_BYTES + HIGH_BYTES + SCALE_BYTES);

    const int tid = threadIdx.x, wave = tid >> 5, sub_lane = tid & 15;
    const int f_c = tid & 1;
    const auto swizzle = [](int row, int c) { return row * 2 + (c ^ ((row >> 2) & 1)); };
    const __half2 magic = __floats2half2_rn(-1024.0f, -1024.0f);

    int fb, e, row0, nrows;
    if (!work_item<BN, D_NFB>(b, ts, tiles, off, blockIdx.x, fb, e, row0, nrows)) return;
    const int live_tiles = (nrows + 15) / 16;
    if (tid < BN) srow[tid] = tid < nrows ? row0 + tid : -1;
    __syncthreads();

    const uint2* f_ptr = reinterpret_cast<const uint2*>(b.blob[e - b.e0] + geo.down_off + (size_t) (fb * ROWS + (tid >> 1)) * geo.d_row);
    uint4 f_codes;
    uint32_t f_high = 0, f_dm = 0;
    ActStage<BN> as;
    as.init(h, H_LD, srow, tid);
    const auto fetch_stage = [&](int s) {
        const uint2* words = f_ptr + (2 * s + f_c) * 3;
        const uint2 w0 = words[0], w1 = words[1], w2 = words[2];
        f_codes = make_uint4(w1.x, w1.y, w2.x, w2.y);
        f_high = w0.y;
        f_dm = w0.x;
        as.fetch(s);
    };
    const auto commit_stage = [&]() {
        const int row = tid >> 1;
        s_codes[swizzle(row, f_c)] = f_codes;
        s_high[f_c * ROWS + row] = f_high;
        s_scale[f_c * ROWS + row] = f_dm;
        as.commit(s_act);
    };
    v8f acc[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) acc[j] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const auto compute_stage = [&]() {
        const int row = wave * 16 + sub_lane;
        const uint4 raw[2] = {s_codes[swizzle(row, 0)], s_codes[swizzle(row, 1)]};
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const __half2 sb = __builtin_bit_cast(__half2, s_scale[kb * ROWS + row]);
            const __half2 scale2 = __low2half2(sb), bias2 = __high2half2(sb);

            const uint32_t words[4] = {raw[kb].x, raw[kb].y, raw[kb].z, raw[kb].w};
            const uint32_t hb = s_high[kb * ROWS + row];
            __half2 hh[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t lo = (words[i] & 0x0F0F0F0FU) | spread_high_bits((hb >> (4 * i)) & 0xFU);
                const uint32_t hi = ((words[i] >> 4U) & 0x0F0F0F0FU) | spread_high_bits((hb >> (16 + 4 * i)) & 0xFU);
                codes_to_halves(lo, magic, scale2, bias2, hh[2 * i], hh[2 * i + 1]);
                codes_to_halves(hi, magic, scale2, bias2, hh[8 + 2 * i], hh[8 + 2 * i + 1]);
            }
            v16h a_lo, a_hi;
            __builtin_memcpy(&a_lo, &hh[0], 32);
            __builtin_memcpy(&a_hi, &hh[8], 32);
            mma_tiles<BN>(acc, a_lo, a_hi, s_act, kb, sub_lane, live_tiles);
        }
    };
    fetch_stage(0);
    for (int s = 0; s < D_NS; ++s) {
        commit_stage();
        __syncthreads();
        if (s + 1 < D_NS) fetch_stage(s + 1);
        compute_stage();
        __syncthreads();
    }
    down_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, dm);
#else
    (void) b; (void) geo; (void) ts; (void) tiles; (void) off; (void) h; (void) dm;
    __builtin_trap();
#endif
}

}

bool covers(int gu_type) { return gu_type == T_Q4_K || gu_type == T_Q5_K; }

bool covers_down(int d_type) { return d_type == GGML_TYPE_Q5_1; }

void gate_up(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t n,
             int n_expert, int64_t work_bound, const uint8_t* act, const int32_t* src, uint8_t* out, cudaStream_t s) {

    const unsigned grid = (unsigned) std::max<int64_t>(1, work_bound * GU_NFB);
    const bool q5k = g.gu_type == T_Q5_K;
    if (pick_bn(n, n_expert) == 2 * kTileRows) {
        if (q5k) gate_up_kernel<T_Q5_K, 2 * kTileRows><<<grid, THREADS, 0, s>>>(b, g, ts, tiles, off, act, src, out);
        else gate_up_kernel<T_Q4_K, 2 * kTileRows><<<grid, THREADS, 0, s>>>(b, g, ts, tiles, off, act, src, out);
    } else {
        if (q5k) gate_up_kernel<T_Q5_K, kTileRows><<<grid, THREADS, 0, s>>>(b, g, ts, tiles, off, act, src, out);
        else gate_up_kernel<T_Q4_K, kTileRows><<<grid, THREADS, 0, s>>>(b, g, ts, tiles, off, act, src, out);
    }
}

void down(const Batch& b, const NativeGeom& g, const int32_t* ts, const int2* tiles, const int32_t* off, int64_t n, int n_expert,
          int64_t work_bound, const uint8_t* h, float* dm, cudaStream_t s) {
    const unsigned grid = (unsigned) std::max<int64_t>(1, work_bound * D_NFB);
    if (pick_bn(n, n_expert) == 2 * kTileRows) down_kernel<2 * kTileRows><<<grid, THREADS, 0, s>>>(b, g, ts, tiles, off, h, dm);
    else down_kernel<kTileRows><<<grid, THREADS, 0, s>>>(b, g, ts, tiles, off, h, dm);
}

}
