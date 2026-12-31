#include "hero/program/adapt_decay.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>

using hero::program::adapt_decay_checked;
using hero::program::kAdaptDecayDefault;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
}

int main() {

    for (double v : {0.0, 0.25, 0.5, 0.7, 0.9, 0.97, 0.999, 1.0}) {
        check(adapt_decay_checked(v, nullptr) == (float) v, "a value in 0..1 is kept");
    }

    check(adapt_decay_checked(0.7, nullptr) == kAdaptDecayDefault, "the default stays 0.7");

    for (double v : {1.0000001, 1.5, 2.0, 1e30, -0.1, -1.0, -1e30}) {
        check(adapt_decay_checked(v, nullptr) == kAdaptDecayDefault, "an out-of-range value falls back to the default");
    }
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    check(adapt_decay_checked(inf, nullptr) == kAdaptDecayDefault, "inf falls back");
    check(adapt_decay_checked(-inf, nullptr) == kAdaptDecayDefault, "-inf falls back");
    check(adapt_decay_checked(nan, nullptr) == kAdaptDecayDefault, "NaN falls back");

    for (double v : {-5.0, 0.3, 7.0, nan, inf}) {
        const float r = adapt_decay_checked(v, nullptr);
        check(std::isfinite(r) && r >= 0.f && r <= 1.f, "the result is finite and in 0..1");
    }

    float usage = 1.f;
    const float d = adapt_decay_checked(1.5, nullptr);
    for (int i = 0; i < 100000; ++i) usage = usage * d + 1.f;
    check(std::isfinite(usage), "counts stay finite with the value the engine ends up using");
    std::printf("adapt_decay_test: %d checks passed\n", checks);
    return 0;
}
