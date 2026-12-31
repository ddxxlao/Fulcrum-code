#include "hero/program/adapt_decay.hpp"
#include "hero/program/expert_swaps.hpp"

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
    {
        const float heat[]{3, 0, 5, 2, 1, 2, 9, 1};
        const int32_t slots[]{0, 1, -1, -1, 2, 3, -1, -1};
        const auto none = [](int, int) { return false; };
        const auto swaps = hero::program::rank_swaps(heat, slots, 4, 2, 1.5f, none);
        check(swaps.size() == 2 && swaps[0].layer == 1 && swaps[0].gain == 8 && swaps[1].layer == 0 &&
              swaps[1].in == 2 && swaps[1].out == 1, "rank globally and replace within a layer");
        const auto held = [](int l, int e) { return l == 1 && e == 2; };
        const auto one = hero::program::rank_swaps(heat, slots, 4, 1, 5, held);
        check(one.size() == 1 && one.front().layer == 0, "exclude remote experts and allow threshold equality");
        check(hero::program::rank_swaps(heat, slots, 4, 1, 5.1f, held).empty(), "minimum gain");
        check(hero::program::rank_swaps(heat, slots, 4, 0, 0, none).empty(), "no swap capacity");
        auto batch = hero::program::SwapBatch::select(5, 3);
        check(batch.first == 0 && batch.size() == 3, "bounded first upload");
        batch = hero::program::SwapBatch::select(5, 3, batch.end);
        check(batch.first == 3 && batch.size() == 2, "partial final upload");
        batch = hero::program::SwapBatch::select(2, 0);
        check(batch.first == 0 && batch.end == 2, "pipeline takes the full new range");
        check(hero::program::SwapBatch::select(0, 0).size() == 0, "empty upload");
    }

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
