#pragma once

#include <cstddef>
#include <cstdint>

namespace hero::prefill::ws {

int mode();

bool supported(int gu_type, int d_type);

int fast();

void set_fast(int v);

void set_mode(int v);

bool faster(int ggml_type, double u);

constexpr uint64_t kAlign = 8;

struct alignas(16) Chunk {
    int32_t j, row0, rows, pad;
};
constexpr int kChunkRows = 64;

inline size_t max_chunks(int64_t rows, int64_t n_expert) { return (size_t) (rows / kChunkRows + n_expert); }

size_t chunks(const int32_t* order, size_t n, const int32_t* cnt, const int32_t* bounds, Chunk* out);

struct Layer {
    int gu_type = -1, d_type = -1;
    const void* w = nullptr;
    const int64_t* xoff = nullptr;
    int64_t down_off = 0;
    const Chunk* chunks = nullptr;
    int64_t nchunks = 0;
    int64_t rows = 0;
    int n = 0;
    const void* xq = nullptr;
    float* gu = nullptr;
    const void* hq = nullptr;
    float* dm = nullptr;
};

bool gate_up(const Layer& L, void* stream);

void down(const Layer& L, void* stream);

}
