#pragma once

#include <cstddef>
#include <cstdint>

namespace tqenc {

inline constexpr int kBlock = 128;
inline constexpr int kStates = 1 << 15;
inline constexpr int kExperimentalVersion = 2;

enum Type : int {
    TQ2_T = 144, TQK6 = 145, TQK7 = 146,
    TQK5X = 224, TQK4X = 225,
    TQK5T = 226, TQK4T = 227
};

bool type_computed(int type);

double codebook_rms(int type);

int type_kbits(int type);
inline int block_bytes(int type) { return type_kbits(type) ? 2 + 4 * type_kbits(type) : 0; }

struct Params {
    int iters = 3;
    int ncand = 1;
    int exact = 0;
    int scale_tries = 1;
    uint16_t fixed_scale = 0;
};

struct BlockResult {
    double err = 0;
    float scale = 0;
    int searches = 0;
    int status = 0;
};

const float* codebook_state(int type, uint32_t state);
const int16_t* codebook_table(int type);

const float* point_table();

uint32_t block_state(int type, const uint8_t* qs, int t);

void decode_blocks(int type, const uint8_t* src, int64_t nblocks, float* out);

BlockResult encode_block(int type, const float* w, const float* h, uint8_t* dst, const Params& p);

double encode_blocks(int type, const float* w, const float* h, int64_t nblocks, uint8_t* dst, const Params& p,
                     int nthreads, double* err_out, int64_t* nonfinite, int64_t* zero_blocks);

float debug_viterbi(int type, const float (*T)[4], const float (*H)[4], int rot, int fixed_c, uint16_t* st);

int debug_groups(int type);
int debug_widx(int type, int p, int j);

void debug_pack(int type, const uint16_t* st, uint8_t* qs);

uint16_t float_to_half(float f);
float half_to_float(uint16_t h);

}
