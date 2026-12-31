#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace hero::prefill {

class KvaFloorRegistry {
public:
    explicit KvaFloorRegistry(size_t cap = 8) : cap_(cap) {}

    template <class Token>
    void note(const Token* ids, int64_t floor) {
        if (floor <= 0) return;
        ++clock_;
        for (Entry& e : v_)
            if ((int64_t) e.ids.size() == floor && std::equal(e.ids.begin(), e.ids.end(), ids)) { e.used = clock_; return; }
        Entry e;
        e.ids.assign(ids, ids + floor);
        e.used = clock_;
        if (v_.size() >= cap_) {
            size_t lru = 0;
            for (size_t i = 1; i < v_.size(); ++i) if (v_[i].used < v_[lru].used) lru = i;
            v_.erase(v_.begin() + (std::ptrdiff_t) lru);
        }
        v_.push_back(std::move(e));
    }

    template <class Token>
    int64_t floor_for(const Token* ids, int64_t n) const {
        int64_t best = 0;
        for (const Entry& e : v_) {
            const int64_t m = std::min<int64_t>(n, (int64_t) e.ids.size());
            int64_t i = 0;
            while (i < m && (int64_t) ids[i] == e.ids[(size_t) i]) ++i;
            best = std::max(best, i);
        }
        return best;
    }

    size_t size() const { return v_.size(); }
    void clear() { v_.clear(); }

private:
    struct Entry {
        std::vector<int64_t> ids;
        uint64_t used = 0;
    };
    std::vector<Entry> v_;
    size_t cap_;
    uint64_t clock_ = 0;
};

}
