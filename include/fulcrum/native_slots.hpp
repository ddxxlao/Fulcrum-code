#pragma once

#include "fulcrum/slot_cache.hpp"

#include <map>

namespace fulcrum {

class NativeSlots {
    struct Group {
        SlotCache cache;
        std::vector<int32_t> physical;
    };

    std::map<uint64_t, Group> groups_;
    std::vector<Group*> group_;
    std::vector<int32_t> map_;
    std::vector<SlotCache::fill> uploads_, cpu_;
    int width_ = 0;

public:
    NativeSlots() = default;
    NativeSlots(const NativeSlots&) = delete;
    NativeSlots& operator=(const NativeSlots&) = delete;

    void init(std::span<const uint64_t> sizes, int experts, std::span<const int32_t> initial,
              std::span<const uint64_t> capacities) {
        if (sizes.empty() || sizes.size() > INT32_MAX || experts <= 0 ||
            initial.size() != sizes.size() * experts || capacities.empty() || capacities.size() > INT32_MAX)
            throw std::invalid_argument("invalid native cache dimensions");
        width_ = experts;
        groups_.clear();
        group_.clear();
        map_.resize(initial.size());
        std::vector<int32_t> owner(capacities.size(), -1);
        for (size_t l = 0; l < sizes.size(); ++l) {
            if (!sizes[l]) throw std::invalid_argument("zero-sized expert");
            group_.push_back(&groups_[sizes[l]]);
            for (int e = 0; e < experts; ++e) {
                const int slot = initial[l * experts + e];
                if (slot == -1) continue;
                if (slot < 0 || size_t(slot) >= capacities.size() || owner[slot] >= 0 || capacities[slot] < sizes[l])
                    throw std::invalid_argument("invalid native cache slot");
                owner[slot] = int(l);
            }
        }
        std::vector<int32_t> logical(capacities.size());
        for (size_t s = capacities.size(); s-- > 0;) {
            if (owner[s] < 0) continue;
            auto& slots = group_[owner[s]]->physical;
            logical[s] = int(slots.size());
            slots.push_back(int(s));
        }
        for (auto& entry : groups_) {
            auto& g = entry.second;
            if (!g.physical.empty()) g.cache.init(int(sizes.size()), experts, int(g.physical.size()));
        }
        for (size_t l = 0; l < sizes.size(); ++l) {
            auto& c = group_[l]->cache;
            if (c.empty == 0) continue;
            auto* row = map_.data() + l * experts;
            std::fill_n(row, experts, c.empty);
            c.slot_map[l] = row;
            for (int e = 0; e < experts; ++e) {
                const auto s = initial[l * experts + e];
                if (s >= 0) c.seed(int(l), e, logical[s]);
            }
        }
    }

    int slot(int layer, int expert) const {
        const auto& g = *group_.at(layer);
        if (expert < 0 || expert >= width_) throw std::out_of_range("invalid expert");
        const auto index = map_[size_t(layer) * width_ + expert];
        return index < g.cache.empty ? g.physical[index] : -1;
    }

    Placement plan(int layer, std::span<const int32_t> ids, uint64_t bytes, const TimelineProfile& p, int cap) {
        auto& g = *group_.at(layer);
        if (&groups_.at(bytes) != &g) throw std::invalid_argument("mismatched layer size");
        if (!g.physical.empty()) return g.cache.plan(layer, ids, bytes, &p, width_, uploads_, cpu_, cap);
        int misses = 0;
        for (auto it = ids.begin(); it != ids.end(); ++it) {
            if (*it < 0 || *it >= width_) throw std::out_of_range("invalid expert");
            misses += std::find(ids.begin(), it, *it) == it;
        }
        return {0, misses, bytes, 0, timeline_split(p, 0, misses, bytes, 0)};
    }
};

}
