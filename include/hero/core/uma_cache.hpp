#pragma once

#include <cstdint>
#include <cstdlib>

namespace hero::core {

inline uint64_t uma_desktop_reserve_bytes(uint64_t total_ram, const char* env_gib = std::getenv("HERO_UMA_RESERVE_GIB")) {
    constexpr uint64_t GiB = 1ull << 30;
    if (env_gib != nullptr && env_gib[0] != '\0') {
        char* end = nullptr;
        const double v = std::strtod(env_gib, &end);
        if (end != env_gib && v >= 0.0) return (uint64_t) (v * (double) GiB);
    }
    const uint64_t pct = total_ram / 100 * 8;
    return pct > 8 * GiB ? pct : 8 * GiB;
}

inline uint64_t uma_cache_room_bytes(uint64_t available, uint64_t reserve) {
    return available > reserve ? available - reserve : 0;
}

}
