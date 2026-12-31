#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace hero::program {

struct SwapBatch {
    size_t first = 0, end = 0;

    static SwapBatch select(size_t total, size_t limit, size_t offset = 0) {
        const size_t start = std::min(total, offset);
        return {start, limit ? start + std::min(limit, total - start) : total};
    }

    size_t size() const { return end - first; }
};

struct ExpertSwap {
    float gain;
    int32_t layer, in, out;
};

template<class Excluded>
std::vector<ExpertSwap> rank_swaps(std::span<const float> usage, std::span<const int32_t> host_res,
                                   int64_t width, int64_t limit, float min_gain, Excluded excluded) {
    if (limit <= 0 || width <= 0 || usage.size() != host_res.size() || usage.size() % width) return {};
    const auto layers = int64_t(usage.size() / width);
    std::vector<ExpertSwap> swaps;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage.data() + l * width;
        const int32_t* r = host_res.data() + l * width;
        for (int32_t e = 0; e < (int32_t) width; ++e) {
            if (r[e] >= 0) vict.emplace_back(u[e], e);
            else if (u[e] >= 2.0f && !excluded(l, e)) cand.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + min_gain) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const ExpertSwap& a, const ExpertSwap& b) { return a.gain > b.gain; });
    if (int64_t(swaps.size()) > limit) swaps.resize((size_t) limit);
    return swaps;
}

}
