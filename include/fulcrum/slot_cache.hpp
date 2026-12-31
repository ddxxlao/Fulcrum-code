#pragma once

#include "fulcrum/timeline.hpp"

#include <set>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace fulcrum {

struct Placement {
    int hits;
    int misses;
    uint64_t expert_bytes;
    uint64_t available_bytes;
    TimelineSplit split;
};

class SlotCache {
public:
    struct fill {
        int32_t expert;
        int32_t slot;
    };

    int32_t empty = 0;
    std::vector<int32_t*> slot_map;

    void init(int32_t layers, int32_t experts, int32_t slots) {
        if (layers < 1 || experts < 1 || slots < 1) throw std::invalid_argument("invalid cache dimensions");
        empty = slots;
        width_ = experts;
        epoch_ = 0;
        slot_map.assign(layers, nullptr);
        frequencies_.assign(size_t(layers) * experts, 0);
        resident_.assign(slots, {});
        order_.clear();
        for (int s = 0; s < slots; ++s) order_.emplace(0, 0, s);
        seen_.assign(experts, 0);
        active_.reserve(experts);
        misses_.reserve(experts);
        pinned_.reserve(experts);
    }

    void seed(int layer, int expert, int slot) {
        if (epoch_ || layer < 0 || size_t(layer) >= slot_map.size() || !slot_map[layer] ||
            expert < 0 || expert >= width_ || slot < 0 || slot >= empty ||
            resident_[slot].layer >= 0 || slot_map[layer][expert] != empty)
            throw std::invalid_argument("invalid initial expert residency");
        resident_[slot] = {layer, expert, 0, 0};
        slot_map[layer][expert] = slot;
    }

    Placement plan(int layer, std::span<const int32_t> ids, uint64_t expert_bytes,
                   const TimelineProfile* profile, int zero_slots,
                   std::vector<fill>& uploads, std::vector<fill>& cpu, int max_uploads = INT32_MAX) {
        if (layer < 0 || size_t(layer) >= slot_map.size() || !slot_map[layer] || ids.empty() || !expert_bytes)
            throw std::invalid_argument("invalid expert lookup");
        auto* slots = slot_map[layer];
        if (++epoch_ == 0) throw std::overflow_error("cache clock exhausted");
        uploads.clear();
        cpu.clear();
        active_.clear();
        misses_.clear();
        for (int e : ids) {
            if (e < 0 || e >= width_) throw std::out_of_range("invalid routed expert");
            ++frequency(layer, e);
            if (seen_[e] == epoch_) continue;
            seen_[e] = epoch_;
            if (slots[e] >= empty) misses_.push_back(e);
            else if (slots[e] >= 0) active_.push_back(slots[e]);
            else throw std::logic_error("negative cache slot");
        }
        const int hits = int(active_.size()), misses = int(misses_.size());
        const int free = std::min(empty - hits, max_uploads);
        if (free < 0 || uint64_t(free) > UINT64_MAX / expert_bytes)
            throw std::overflow_error("invalid cache headroom");
        const uint64_t available = free * expert_bytes;
        const auto split = profile ? timeline_split(*profile, hits, misses, expert_bytes, available)
                                   : TimelineSplit{misses, 0, 0};
        if (split.transfers > free || misses - split.transfers > zero_slots)
            throw std::runtime_error("expert placement exceeds backend capacity");
        pinned_.clear();
        for (int s : active_) {
            const auto& r = resident_[s];
            pinned_.push_back(order_.extract({r.count, r.last, s}));
            if (!pinned_.back()) throw std::logic_error("cache index mismatch");
        }
        for (int j = 0; j < misses; ++j) {
            const int e = misses_[j];
            if (j >= split.transfers) {
                slots[e] = empty + int(cpu.size());
                cpu.push_back({e, slots[e]});
                continue;
            }
            pinned_.push_back(order_.extract(order_.begin()));
            const int s = std::get<2>(pinned_.back().value());
            auto& r = resident_[s];
            if (r.layer >= 0) slot_map[r.layer][r.expert] = empty;
            r = {layer, e, 0, epoch_};
            slots[e] = s;
            uploads.push_back({e, s});
        }
        for (auto& node : pinned_) {
            const int s = std::get<2>(node.value());
            auto& r = resident_[s];
            r.count = frequency(r.layer, r.expert);
            r.last = epoch_;
            node.value() = {r.count, r.last, s};
            order_.insert(std::move(node));
        }
        return {hits, misses, expert_bytes, available, split};
    }

private:
    struct Resident {
        int layer = -1, expert = -1;
        uint64_t count = 0, last = 0;
    };
    int width_ = 0;
    uint64_t epoch_ = 0;
    std::vector<uint64_t> frequencies_, seen_;
    std::vector<Resident> resident_;
    std::set<std::tuple<uint64_t, uint64_t, int>> order_;
    std::vector<decltype(order_)::node_type> pinned_;
    std::vector<int> active_, misses_;

    uint64_t& frequency(int layer, int e) { return frequencies_[size_t(layer) * width_ + e]; }
};

}
