#pragma once

#include <cstddef>

namespace hero::core {

inline int dflash2_auto_cap(bool uma, int cc_major) {
    if (uma) return 5;
    if (cc_major == 12) return 6;
    return 0;
}

inline bool dflash2_small_nvidia(bool cuda, size_t total_bytes) { return cuda && total_bytes < ((size_t) 13 << 30); }

}
