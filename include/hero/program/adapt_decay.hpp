#pragma once

#include <cmath>
#include <cstdio>

namespace hero::program {

constexpr float kAdaptDecayDefault = 0.7f;

inline float adapt_decay_checked(double v, std::FILE* log = stderr) {
    if (std::isfinite(v) && v >= 0.0 && v <= 1.0) return (float) v;
    if (log != nullptr)
        std::fprintf(log, "hero: --adapt-decay %g is not between 0 and 1; using %g (counts above 1 grow without end and the swap gains turn NaN)\n",
                     v, (double) kAdaptDecayDefault);
    return kAdaptDecayDefault;
}

}
