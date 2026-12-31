#pragma once

#include <cstdint>

namespace hero::spec {

inline constexpr int64_t kSpecNotStarted = -1;

inline constexpr bool spec_loop_runs(int64_t spec_pos, int64_t produced, int64_t max_new, bool ended) {
    return spec_pos >= 0 && produced < max_new && !ended;
}

}
