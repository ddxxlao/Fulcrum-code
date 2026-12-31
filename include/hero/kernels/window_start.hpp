#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HERO_WINDOW_START_HD __host__ __device__
#else
#define HERO_WINDOW_START_HD
#endif

namespace hero::kernels {

HERO_WINDOW_START_HD inline int window_start(int n_kv, int window, int floor) {
    int start = n_kv > window ? n_kv - window : 0;
    if (floor > start) start = floor;
    if (start > n_kv - 1) start = n_kv > 0 ? n_kv - 1 : 0;
    return start;
}

}
