#pragma once

#include <algorithm>
#include <cstdint>

namespace hero::program::stage_reserve {

constexpr int64_t kWindowMib = 96;
constexpr int64_t kDrafterMib = 1000;

struct Inputs {
    int64_t base_reserve_mib = 0;
    int64_t prompt_buffers_mib = 0;
    bool later = false;
    bool drafter = false;
    int64_t pipe_window_mib = 0;
    int64_t pipe_snap_mib = 0;
};

inline int64_t reserve_mib(const Inputs& in) {
    return in.base_reserve_mib + in.prompt_buffers_mib + (in.later ? kWindowMib : in.pipe_snap_mib) + in.pipe_window_mib +
           (in.drafter ? kDrafterMib : 0);
}

inline int64_t room_bytes(int64_t free_bytes, const Inputs& in) {
    return std::max<int64_t>(free_bytes - (reserve_mib(in) << 20), 0);
}

constexpr int64_t kGraphMib = 6;
constexpr int64_t kInstantiateBurstMib = 48;

inline int64_t proposed_window_mib(int max_window_t) {
    const int64_t sizes = std::max<int64_t>(max_window_t, 1);
    return kWindowMib + (sizes - 1) * kGraphMib + kInstantiateBurstMib;
}

inline int64_t proposed_reserve_mib(const Inputs& in, int max_window_t) {
    Inputs p = in;
    int64_t r = reserve_mib(p);
    if (in.later) r += proposed_window_mib(max_window_t) - kWindowMib;
    return r;
}

}
