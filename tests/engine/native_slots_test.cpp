#include "fulcrum/native_slots.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>

int main() {
    constexpr int layers = 8, width = 32, slots = 36;
    std::array<uint64_t, layers> sizes{};
    std::array<int32_t, width * layers> initial, frequency{}, last{};
    std::array<uint64_t, slots> capacities{};
    std::array<int, slots> owner{};
    initial.fill(-1);
    for (int l = 0; l < layers; ++l) sizes[l] = 32 * (1 + l % 2);
    for (int s = 0; s < slots; ++s) {
        owner[s] = s % layers * width + s / layers;
        initial[owner[s]] = s;
        capacities[s] = sizes[owner[s] / width];
    }
    fulcrum::NativeSlots cache;
    cache.init(sizes, width, initial, capacities);
    std::mt19937 random(19);
    std::array<int32_t, width> permutation;
    std::iota(permutation.begin(), permutation.end(), 0);
    for (int step = 1; step <= 5000; ++step) {
        const int layer = random() % layers;
        const int cap = random() % 15;
        std::shuffle(permutation.begin(), permutation.end(), random);
        std::span<const int32_t> ids(permutation.data(), 1 + random() % width);
        std::array<bool, slots> active{};
        std::vector<int> misses, victims;
        int hits = 0;
        for (int e : ids) {
            const int key = layer * width + e;
            ++frequency[key];
            last[key] = step;
            const auto slot = initial[key];
            if (slot < 0) misses.push_back(key);
            else {
                active[slot] = true;
                ++hits;
            }
        }
        for (int s = 0; s < slots; ++s)
            if (!active[s] && capacities[s] == sizes[layer]) victims.push_back(s);
        auto score = [&](int s) { return std::tuple(frequency[owner[s]], last[owner[s]], -s); };
        std::sort(victims.begin(), victims.end(), [&](int a, int b) { return score(a) < score(b); });
        const auto result = cache.plan(layer, ids, sizes[layer], {100,1,1,1,8}, cap);
        const int n = std::min<int>(cap, victims.size());
        if (result.available_bytes != sizes[layer] * n || result.hits != hits ||
            result.misses != int(misses.size()) || result.split.transfers != std::min<int>(n, misses.size())) return 1;
        for (int j = 0; j < result.split.transfers; ++j) {
            const int s = victims[j];
            initial[owner[s]] = -1;
            owner[s] = misses[j];
            initial[owner[s]] = s;
        }
        for (int key = 0; key < width * layers; ++key)
            if (cache.slot(key / width, key % width) != initial[key]) return 2;
    }
}
