#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace fulcrum {

enum class Residency { Invalid, Host, Device, Peer, Remote, Skipped };

struct ExpertGroup {
    int32_t expert;
    int first;
    int last;
    int rank;
    Residency residency;
};

class RoutingPlan {
public:
    static constexpr int capacity = 128;

    template<class Lookup>
    bool build(std::span<const int32_t> ids, int width, int skip_rank, Lookup lookup) {
        count_ = hits_ = misses_ = skipped_ = 0;
        if (width <= 0 || ids.empty() || ids.size() > capacity || ids.size() % width != 0) return false;

        std::array<uint8_t, capacity * 2> slots{};
        for (int i = 0; i < int(ids.size()); ++i) {
            const int32_t id = ids[i];
            const int rank = i % width;
            auto slot = (uint32_t(id) * 2654435769u) >> 24;
            while (slots[slot] && groups_[slots[slot] - 1].expert != id)
                slot = (slot + 1) % slots.size();
            next_[i] = -1;
            if (slots[slot] == 0) {
                groups_[count_] = {id, i, i, rank, lookup(id)};
                slots[slot] = uint8_t(++count_);
            } else {
                auto& group = groups_[slots[slot] - 1];
                next_[group.last] = int16_t(i);
                group.last = i;
                group.rank = std::min(group.rank, rank);
            }
        }
        for (int i = 0; i < count_; ++i) {
            auto& group = groups_[i];
            if (group.residency == Residency::Device) ++hits_;
            if (group.residency != Residency::Host) continue;
            if (skip_rank > 0 && group.rank >= skip_rank) {
                group.residency = Residency::Skipped;
                ++skipped_;
            } else {
                ++misses_;
            }
        }
        return true;
    }

    std::span<const ExpertGroup> groups() const { return {groups_.data(), size_t(count_)}; }
    int hits() const { return hits_; }
    int misses() const { return misses_; }
    int skipped() const { return skipped_; }

    template<class Visit>
    void for_each_entry(int first, Visit visit) const {
        for (int i = first; i >= 0; i = next_[i]) visit(i);
    }

private:
    std::array<ExpertGroup, capacity> groups_;
    std::array<int16_t, capacity> next_;
    int count_ = 0, hits_ = 0, misses_ = 0, skipped_ = 0;
};

}
