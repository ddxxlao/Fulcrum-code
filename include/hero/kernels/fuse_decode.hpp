#pragma once

#include <cstdlib>

namespace hero::kernels {
inline bool fuse_decode() {
    static const bool on = [] {
        const char* e = std::getenv("HERO_FUSE_DECODE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}
}
