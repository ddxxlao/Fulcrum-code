#pragma once

#include "hero/program/batch_slot.hpp"

#include <cstdio>

namespace hero::program {

inline void batch_done(int index, const BatchSlot& slot, const char* reason) {
    const double ms = std::chrono::duration<double, std::milli>(BatchSlot::Clock::now() - slot.t0).count();
    std::printf("BDONE %d %lld %s %.1f\n", index, (long long) slot.produced, reason, ms);
}

inline bool emit_verified(int index, BatchSlot& slot, int32_t input, int32_t output,
                          const std::vector<int64_t>& eos, int64_t context, bool cache_enabled) {
    const char* reason = slot.commit(input, output, eos, context, cache_enabled);
    std::printf("BT %d %d\n", index, (int) output);
    if (reason) batch_done(index, slot, reason);
    return !reason;
}

}
